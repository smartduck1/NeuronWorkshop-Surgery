"""Merge task vectors, inspect module groups and measure quantization loss."""

from __future__ import annotations


import torch


Q4_BLOCK = 32


def is_q4_key(k, t):
    return (
        k.startswith("encoder.layers.")
        and k.endswith(".weight")
        and (t.ndim in (2, 3))
        and (t.ndim == 2 or t.shape[-1] == 1)
    )


def q4_quantize(t):
    """Exact simulation of q4_export.py symmetric 4-bit block-32 quantization."""
    orig_shape = t.shape
    w = t.float().reshape(orig_shape[0], -1)
    N, K = w.shape
    pad = -K % Q4_BLOCK
    if pad:
        w = torch.nn.functional.pad(w, (0, pad))
    wb = w.reshape(N, -1, Q4_BLOCK)
    s = wb.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / 7.0
    q = torch.clamp(torch.round(wb / s), -8, 7)
    return (q * s).reshape(N, -1)[:, :K].reshape(orig_shape)


def q4_scale_preserve_snap(base_w, merged_w, damp=0.5):
    """Q4-aware merge stabilizer: if a merged 32-weight block increases max(|w|) over base_w
    (widening the quantization step for all 32 weights), gently pull outliers back toward base's scale."""
    orig_shape = merged_w.shape
    wb = base_w.float().reshape(orig_shape[0], -1)
    wm = merged_w.float().reshape(orig_shape[0], -1)
    N, K = wm.shape
    pad = -K % Q4_BLOCK
    if pad:
        wb = torch.nn.functional.pad(wb, (0, pad))
        wm = torch.nn.functional.pad(wm, (0, pad))
    wb = wb.reshape(N, -1, Q4_BLOCK)
    wm = wm.reshape(N, -1, Q4_BLOCK)
    sb = wb.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    sm = wm.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    target_max = sb + (1.0 - damp) * (sm - sb)
    cap = torch.where(sm > sb, target_max, sm)
    wm = torch.clamp(wm, -cap, cap)
    return wm.reshape(N, -1)[:, :K].reshape(orig_shape)


def layer_match(k, mask):
    if mask == "all":
        return True
    if mask == "encoder":
        return k.startswith("encoder.")
    if mask == "enc_low":
        return k.startswith("encoder.subsampling.") or any(
            (f"encoder.layers.{i}." in k for i in range(16))
        )
    if mask == "enc_high":
        return any((f"encoder.layers.{i}." in k for i in range(16, 24))) or k.startswith(
            "encoder_projector."
        )
    if mask == "dec_joint":
        return k.startswith("decoder.") or k.startswith("joint.")
    raise ValueError(f"Unknown layer-mask: {mask}")


def module_group(k):
    if "subsampling" in k:
        return "subsampling"
    for a, b in [(0, 5), (6, 11), (12, 17), (18, 23)]:
        if any((f"layers.{i}." in k for i in range(a, b + 1))):
            return f"enc_{a}_{b}"
    if "encoder_projector" in k:
        return "enc_proj"
    if k.startswith("decoder."):
        return "decoder"
    if k.startswith("joint."):
        return "joint"
    return "other"


def _validate_mix(deltas,weights,density,*,matrix=False):
    import math
    if not deltas or len(deltas)!=len(weights) or not 0<density<=1:
        raise ValueError("One weight per edit and density in (0,1] required")
    if not all(math.isfinite(float(w))for w in weights):
        raise ValueError("Nonfinite mixture weight")
    for d in deltas:
        if (d.shape!=deltas[0].shape or not d.numel() or not d.is_floating_point() or
            d.device!=deltas[0].device or d.dtype!=deltas[0].dtype or
            matrix and d.ndim!=2 or not torch.isfinite(d).all()):
            raise ValueError("Supply finite, aligned edits in one precision on the same device")


def merge_ties(deltas, weights, density=0.5, *, reduction="mean"):
    """Elect a sign and average agreeing edits by absolute weight. 'sum' reproduces legacy scaling."""
    _validate_mix(deltas,weights,density)
    if reduction not in ("mean","sum"):
        raise ValueError("Choose mean or sum")
    trimmed = []
    for d, w in zip(deltas, weights):
        flat = d.abs().reshape(-1)
        if density < 1.0 and flat.numel() > 16:
            k = max(1, int(flat.numel() * density))
            thresh = torch.topk(flat, k, largest=True, sorted=False).values.min()
            t = torch.where(d.abs() >= thresh, d, torch.zeros_like(d))
        else:
            t = d
        trimmed.append(t * w)
    signed_sum = sum(trimmed)
    elected = torch.sign(signed_sum)
    num = torch.zeros_like(signed_sum)
    cnt = torch.zeros_like(signed_sum)
    for t,w in zip(trimmed,weights):
        agree = (torch.sign(t) == elected) & (t != 0)
        num += torch.where(agree, t, torch.zeros_like(t))
        cnt += agree.float()*abs(w)
    return num if reduction=="sum" else num/torch.where(cnt>0,cnt,torch.ones_like(cnt))


def merge_della(deltas, weights, density=0.55):
    """Deterministic magnitude-ranked pruning with a bounded rescale."""
    _validate_mix(deltas,weights,density)
    out = torch.zeros_like(deltas[0])
    for d, w in zip(deltas, weights):
        if density < 1.0 and d.numel() > 16:
            ad = d.abs().reshape(-1)
            ranks = torch.argsort(torch.argsort(ad)).float() / max(1, ad.numel() - 1)
            mask = (ranks.reshape(d.shape) >= 1.0 - density).float()
            scale = d.abs().sum() / (d.abs() * mask).sum().clamp_min(1e-12)
            out += w * d * mask * min(scale.item(), 1.35)
        else:
            out += w * d
    return out


def merge_tsv_2d(deltas, weights, rank_frac=0.35, use_gpu=True):
    """Rank-trimmed task SVD with orthogonalization of combined singular subspaces."""
    _validate_mix(deltas,weights,rank_frac,matrix=True)
    dev = torch.device("cuda") if use_gpu and torch.cuda.is_available() else torch.device("cpu")
    m, n = deltas[0].shape
    r_max = min(m, n)
    k = max(1, int(r_max * rank_frac / len(deltas)))
    Us, Ss, Vs = ([], [], [])
    for d, w in zip(deltas, weights):
        dm = (d * w).to(dev, dtype=torch.float32)
        U, S, Vh = torch.linalg.svd(dm, full_matrices=False)
        Us.append(U[:, :k])
        Ss.append(S[:k])
        Vs.append(Vh[:k, :])
    U_cat = torch.cat(Us, dim=1)
    S_cat = torch.cat(Ss, dim=0)
    V_cat = torch.cat(Vs, dim=0)
    Uu, _, Uvh = torch.linalg.svd(U_cat, full_matrices=False)
    U_orth = Uu @ Uvh
    Vu, _, Vvh = torch.linalg.svd(V_cat, full_matrices=False)
    V_orth = Vu @ Vvh
    merged = U_orth * S_cat.unsqueeze(0) @ V_orth
    return merged.cpu()


def merge_isoc_2d(deltas, weights, iso_alpha=0.25, rank_trim=0.85, use_gpu=True):
    """SVD of a combined task matrix with partial equalization of singular values."""
    _validate_mix(deltas,weights,rank_trim,matrix=True)
    if not 0<=iso_alpha<=1:raise ValueError("Choose a mixing fraction in [0,1]")
    dev = torch.device("cuda") if use_gpu and torch.cuda.is_available() else torch.device("cpu")
    comb = sum((d * w for d, w in zip(deltas, weights))).to(dev, dtype=torch.float32)
    U, S, Vh = torch.linalg.svd(comb, full_matrices=False)
    if rank_trim < 1.0:
        k = max(1, int(len(S) * rank_trim))
        U, S, Vh = (U[:, :k], S[:k], Vh[:k, :])
    s_mean = S.mean()
    S_iso = (1.0 - iso_alpha) * S + iso_alpha * s_mean
    S_iso = S_iso * (S.norm() / S_iso.norm().clamp_min(1e-12))
    return (U * S_iso.unsqueeze(0) @ Vh).cpu()


from workshop_core.merge import parse_bias_edits as parse_bias_edits, stage_merge as stage_merge, stage_bias as stage_bias
