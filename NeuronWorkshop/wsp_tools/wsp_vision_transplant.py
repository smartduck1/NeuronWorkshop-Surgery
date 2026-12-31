"""Inspect a vision tower and test the impact of a mapped visual projection."""

from __future__ import annotations

import math

import os

import re


import time

from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

import torch.nn as nn

import torch.nn.functional as F

from .wsp_spectral import export_diff_to_lora, matrix_spectral_stats

from .wsp_surgery import WeightPatchTransaction

VIS_LAYER_RE = re.compile("(?:vision_tower|visual).*?layers\\.(\\d+)\\.")


def find_vision_layers(model: nn.Module) -> Tuple[Optional[nn.ModuleList], str]:
    """Locate `model.vision_tower.layers` (or ViT encoder layers) cleanly."""
    for path in (
        "model.vision_tower.vision_model.encoder.layers",
        "model.vision_tower.encoder.layers",
        "model.vision_tower.layers",
        "vision_tower.vision_model.encoder.layers",
        "vision_tower.encoder.layers",
        "vision_tower.layers",
        "visual.blocks",
    ):
        cur: Any = model
        ok = True
        for part in path.split("."):
            cur = getattr(cur, part, None)
            if cur is None:
                ok = False
                break
        if ok and isinstance(cur, (nn.ModuleList, list)) and (len(cur) > 0):
            return (cur, path)
    return (None, "")


@torch.no_grad()
def audit_vision_tower(model: nn.Module) -> Dict[str, Any]:
    """X-ray every vision tower layer's spectral concentration & spatial donor value."""
    vis_layers, vpath = find_vision_layers(model)
    if vis_layers is None:
        return {"found": False, "path": "", "num_layers": 0, "layers": []}
    rows: List[Dict[str, Any]] = []
    for idx, vlay in enumerate(vis_layers):
        attn = getattr(vlay, "self_attn", None) or getattr(vlay, "attn", None)
        if attn is None:
            continue
        q_mod = getattr(attn, "q_proj", None)
        v_mod = getattr(attn, "v_proj", None)
        o_mod = getattr(attn, "out_proj", None) or getattr(attn, "o_proj", None)
        if not (isinstance(v_mod, nn.Linear) and isinstance(o_mod, nn.Linear)):
            continue
        if v_mod.weight.device.type == "meta" or o_mod.weight.device.type == "meta":
            continue
        st_v = matrix_spectral_stats(v_mod.weight)
        st_o = matrix_spectral_stats(o_mod.weight)
        st_q = matrix_spectral_stats(q_mod.weight) if isinstance(q_mod, nn.Linear) else None
        Wf_v = v_mod.weight.detach().float()
        Wf_o = o_mod.weight.detach().float()
        if Wf_o.shape[1] == Wf_v.shape[0]:
            S_ov = torch.linalg.svdvals(torch.matmul(Wf_o, Wf_v))
            e2 = S_ov * S_ov
            top32_frac = float(e2[: min(32, len(e2))].sum().item() / (e2.sum().item() + 1e-12))
        else:
            top32_frac = 0.0
        rows.append(
            {
                "layer": idx,
                "d_vis": int(Wf_o.shape[0]),
                "q_headroom_pct": st_q["headroom_pct"] if st_q else 0.0,
                "v_headroom_pct": st_v["headroom_pct"],
                "o_headroom_pct": st_o["headroom_pct"],
                "ov_top32_energy_pct": round(100.0 * top32_frac, 2),
            }
        )
    early = sorted(
        [r for r in rows if r["layer"] <= 3], key=lambda r: r["ov_top32_energy_pct"], reverse=True
    )
    late = sorted(
        [r for r in rows if r["layer"] >= max(4, len(rows) - 5)],
        key=lambda r: r["ov_top32_energy_pct"],
        reverse=True,
    )
    recommended = []
    if early:
        recommended.append(early[0]["layer"])
    if late:
        recommended.extend([r["layer"] for r in late[:2]])
    return {
        "found": True,
        "path": vpath,
        "num_layers": len(vis_layers),
        "d_vis": rows[0]["d_vis"] if rows else 0,
        "recommended_donors": sorted(set(recommended)),
        "layers": rows,
    }


@torch.no_grad()
def extract_multimodal_bridge(
    model: nn.Module, d_vis: int, d_lm: int, device: torch.device
) -> Tuple[torch.Tensor, str]:
    """Extract the model's learned cross-modal bridge matrix `P_mm [d_lm, d_vis]`.
    Only named projectors are candidates. The fallback is for diagnostics.
    """
    proj_linears: List[Tuple[str, nn.Linear]] = []
    for name, mod in model.named_modules():
        if (
            not isinstance(mod, nn.Linear)
            or not mod.weight.is_floating_point()
            or mod.weight.device.type == "meta"
        ):
            continue
        nl = name.lower()
        if any(
            (
                k in nl
                for k in (
                    "multi_modal_projector",
                    "mm_projector",
                    "vision_proj",
                    "visual_proj",
                    "connector",
                    "aligner",
                    "embed_vision",
                    "projector",
                )
            )
        ):
            proj_linears.append((name, mod))
    all_cands = proj_linears
    for name, mod in all_cands:
        if mod.out_features == d_lm and mod.in_features == d_vis:
            return (mod.weight.detach().to(device=device, dtype=torch.float32), f"direct:{name}")
    for i, (n1, m1) in enumerate(all_cands):
        in_ok = m1.in_features == d_vis or (m1.in_features > d_vis and m1.in_features % d_vis == 0)
        if not in_ok:
            continue
        for j, (n2, m2) in enumerate(all_cands):
            if i >= j or n1.split(".")[0] != n2.split(".")[0]:
                continue
            if m2.in_features == m1.out_features and m2.out_features == d_lm:
                P = torch.matmul(
                    m2.weight.detach().float().to(device), m1.weight.detach().float().to(device)
                )
                if m1.in_features > d_vis:
                    k = m1.in_features // d_vis
                    P = P.reshape(d_lm, k, d_vis).mean(dim=1)
                    return (P, f"composed_unshuffle({k}x):{n2}@{n1}")
                return (P, f"composed:{n2}@{n1}")
    for name, mod in all_cands:
        if mod.out_features == d_lm and mod.in_features > d_vis and (mod.in_features % d_vis == 0):
            k = mod.in_features // d_vis
            W = mod.weight.detach().to(device=device, dtype=torch.float32)
            P = W.reshape(d_lm, k, d_vis).mean(dim=1)
            return (P, f"unshuffle_avg({k}x):{name}")
    g = torch.Generator(device=device).manual_seed(20261222)
    Q, _ = torch.linalg.qr(
        torch.randn(max(d_lm, d_vis), min(d_lm, d_vis), generator=g, device=device), mode="reduced"
    )
    P = Q[:d_lm, :d_vis].contiguous() if d_lm >= d_vis else Q[:d_vis, :d_lm].T.contiguous()
    return (P, "fallback_orthonormal")


@torch.no_grad()
def extract_vision_spatial_circuit(
    vis_layers: nn.ModuleList, P_mm: torch.Tensor, donor_indices: Sequence[int], rank: int = 16
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Build low-rank bridged vision spatial OV circuit `B_lm [d_lm, r] @ A_lm [r, d_lm]`
    directly from `vision_tower` donor layers through `P_mm`.
    """
    dev = P_mm.device
    d_lm, d_vis = P_mm.shape
    M_acc = torch.zeros(d_vis, d_vis, dtype=torch.float32, device=dev)
    used = []
    for idx in donor_indices:
        if idx < 0 or idx >= len(vis_layers):
            continue
        vlay = vis_layers[idx]
        attn = getattr(vlay, "self_attn", None) or getattr(vlay, "attn", None)
        v_mod = getattr(attn, "v_proj", None) if attn is not None else None
        o_mod = (
            getattr(attn, "out_proj", None) or getattr(attn, "o_proj", None)
            if attn is not None
            else None
        )
        if not (isinstance(v_mod, nn.Linear) and isinstance(o_mod, nn.Linear)):
            continue
        Wv = v_mod.weight.detach().to(device=dev, dtype=torch.float32)
        Wo = o_mod.weight.detach().to(device=dev, dtype=torch.float32)
        if Wo.shape[1] != Wv.shape[0] or Wo.shape[0] != d_vis or Wv.shape[1] != d_vis:
            continue
        M_ov = torch.matmul(Wo, Wv)
        M_ov = M_ov / (M_ov.norm() + 1e-12)
        M_acc.add_(M_ov)
        used.append(int(idx))
    if not used:
        raise RuntimeError("No valid vision OV donor layers found.")
    M_acc.div_(float(len(used)))
    U_v, S_v, Vh_v = torch.linalg.svd(M_acc, full_matrices=False)
    r = min(rank, len(S_v), d_vis, d_lm)
    P_pinv = torch.linalg.pinv(P_mm, rcond=0.001)
    s_sqrt = S_v[:r].clamp_min(1e-12).sqrt()
    B_lm = torch.matmul(P_mm, U_v[:, :r]) * s_sqrt.unsqueeze(0)
    A_lm = s_sqrt.unsqueeze(1) * torch.matmul(Vh_v[:r, :], P_pinv)
    energy_captured = float((S_v[:r] ** 2).sum().item() / ((S_v**2).sum().item() + 1e-12))
    return (
        B_lm,
        A_lm,
        {
            "donor_layers": used,
            "rank": r,
            "ov_energy_captured_pct": round(100.0 * energy_captured, 2),
        },
    )


@torch.no_grad()
def transplant_vision_into_loop(
    model: nn.Module,
    tok: Any,
    lm_layers: Sequence[nn.Module],
    target_layer_indices: Sequence[int] = (11, 17),
    rank: int = 16,
    strength: float = 0.03,
    max_anchor_kl: float = 0.005,
    out_lora_path: Optional[str] = None,
    *,
    live_chain=None,
    max_case_kl: Optional[float] = None,
) -> Dict[str, Any]:
    """Surgically transplant bridged `vision_tower` 2D/3D spatial OV circuits into the
    anchor-protected free nullspace of looped language layers (`L11`, `L17`), gated by
    strict `WeightPatchTransaction` anchor-KL guard!
    """
    t0 = time.time()
    if not isinstance(rank, int) or rank < 1 or (not 0 < strength <= 1):
        raise ValueError("Invalid rank or strength")
    if out_lora_path and os.path.lexists(out_lora_path):
        raise FileExistsError(out_lora_path)
    if any((i < 0 or i >= len(lm_layers) for i in target_layer_indices)) or len(
        set(target_layer_indices)
    ) != len(target_layer_indices):
        raise ValueError("Duplicate or invalid target layer")
    if any((m.training for m in model.modules())):
        raise ValueError("Call model.eval() before collecting anchors")
    audit = audit_vision_tower(model)
    if not audit["found"] or not audit.get("d_vis"):
        return {"applied": False, "reason": "No vision_tower found on model."}
    vis_layers, _ = find_vision_layers(model)
    dev = next((p for p in model.parameters() if p.device.type != "meta")).device
    cfg = getattr(model.config, "text_config", model.config)
    d_lm = int(getattr(cfg, "hidden_size", 2304))
    d_vis = int(audit["d_vis"])
    P_mm, bridge_kind = extract_multimodal_bridge(model, d_vis=d_vis, d_lm=d_lm, device=dev)
    if bridge_kind == "fallback_orthonormal":
        return {
            "applied": False,
            "reason": "No trained vision projector located",
            "bridge": bridge_kind,
        }
    paths = {id(m): name for name, m in model.named_modules()}
    donors = audit["recommended_donors"] or [0, len(vis_layers) - 1]
    B_vis, A_vis, circ_info = extract_vision_spatial_circuit(vis_layers, P_mm, donors, rank=rank)
    targets: List[Tuple[str, nn.Linear, str]] = []
    for lidx in target_layer_indices:
        if lidx >= len(lm_layers):
            continue
        lay = lm_layers[lidx]
        found_mod = None
        for attr in (
            "self_attn.o_proj.gate_proj",
            "self_attn.o_proj.linear",
            "self_attn.o_proj",
            "mlp.down_proj",
        ):
            cur = lay
            for p in attr.split("."):
                cur = getattr(cur, p, None)
                if cur is None:
                    break
            if (
                isinstance(cur, nn.Linear)
                and cur.weight.is_floating_point()
                and (cur.weight.device.type != "meta")
            ):
                if cur.in_features == d_lm or cur.out_features == d_lm:
                    found_mod = (paths[id(cur)], cur, attr)
                    break
        if found_mod is not None:
            targets.append(found_mod)
    if not targets:
        return {
            "applied": False,
            "reason": "No compatible target modules found in target_layer_indices.",
        }
    anchors = [
        "The capital of France is",
        "Water boils at 100 degrees",
        "def add(a: int, b: int) -> int:\n    return",
        "Newton's Second Law states that force equals",
    ]
    anchor_ids = [tok(p, return_tensors="pt").input_ids.to(dev) for p in anchors]
    act_buf: Dict[str, List[torch.Tensor]] = {n: [] for n, _, _ in targets}
    hooks = []
    for name, mod, _ in targets:
        hooks.append(
            mod.register_forward_hook(
                lambda _m, inp, _o, nm=name: act_buf[nm].append(
                    inp[0].detach().float().reshape(-1, inp[0].shape[-1]).cpu()
                )
            )
        )
    try:
        for ids in anchor_ids:
            _ = model(input_ids=ids)
    finally:
        for h in hooks:
            h.remove()
    base_snap: Dict[str, torch.Tensor] = {}
    tx = WeightPatchTransaction(model)
    patch_metrics: Dict[str, Any] = {}
    for name, mod, _attr in targets:
        mdev = mod.weight.device
        out_d, in_d = mod.weight.shape
        W_norm = float(mod.weight.detach().float().norm().item()) + 1e-08
        base_snap[f"{name}.weight"] = mod.weight.detach().cpu().clone()
        if not act_buf[name]:
            return {"applied": False, "reason": "Target inactive on anchor set", "target": name}
        K_a = torch.cat(act_buf[name], dim=0).to(device=mdev, dtype=torch.float32)
        _, S_a, Vh_a = torch.linalg.svd(K_a, full_matrices=False)
        k_pres = int((S_a > S_a[0] * max(K_a.shape) * torch.finfo(S_a.dtype).eps).sum())
        if not k_pres or k_pres >= in_d:
            return {
                "applied": False,
                "reason": "Degenerate or saturated anchor subspace",
                "target": name,
            }
        V_anchor = Vh_a[:k_pres, :].contiguous()
        if in_d == d_lm and out_d == d_lm:
            lB = B_vis.to(mdev)
            lA = A_vis.to(mdev)
        elif in_d == d_lm:
            Wf = mod.weight.detach().float()
            lA = A_vis.to(mdev)
            lB = torch.matmul(Wf, B_vis.to(mdev))
        else:
            Wf = mod.weight.detach().float()
            lB = B_vis.to(mdev)
            lA = torch.matmul(A_vis.to(mdev), Wf)
        lA_free = lA - torch.matmul(torch.matmul(lA, V_anchor.T), V_anchor)
        dW_raw = torch.matmul(lB, lA_free)
        dW_norm = float(dW_raw.norm().item()) + 1e-12
        if dW_norm <= 1e-09 or W_norm <= 1e-08 or (not math.isfinite(dW_norm)):
            return {"applied": False, "reason": "Degenerate projected update", "target": name}
        scale = strength * W_norm / dW_norm
        lB_s = lB * math.sqrt(scale)
        lA_s = lA_free * math.sqrt(scale)
        leak = float(torch.matmul(F.normalize(lA_s, dim=-1), V_anchor.T).abs().max().item())
        if leak > 0.0001:
            return {"applied": False, "reason": "Anchor leakage", "target": name}
        tx.add_rank_k_patch(name, mod, lB_s, lA_s)
        patch_metrics[name] = {
            "shape": [int(out_d), int(in_d)],
            "anchor_rank": int(k_pres),
            "anchor_orth_err": round(leak, 7),
            "rel_delta_fro": round(strength, 4),
        }
    accepted, akl = tx.commit_with_kl_guard(
        lambda m: torch.cat([m(input_ids=ids).logits[:, -1, :] for ids in anchor_ids], dim=0),
        max_anchor_kl=max_anchor_kl,
        max_case_kl=max_anchor_kl if max_case_kl is None else max_case_kl,
        chain=live_chain,
        label="vision-transplant",
    )
    lora_info = {}
    if accepted and out_lora_path:
        import tempfile

        try:
            path = os.path.abspath(out_lora_path)
            with tempfile.TemporaryDirectory(dir=os.path.dirname(path)) as tmp:
                stage = os.path.join(tmp, os.path.basename(path))
                edit_snap = {
                    f"{name}.weight": mod.weight.detach().cpu().clone() for name, mod, _ in targets
                }
                lora_info = export_diff_to_lora(base_snap, edit_snap, stage, rank=rank)
                if lora_info["num_modules"] != len(targets):
                    raise ValueError("Incomplete export")
                lora_info["path"] = path
                from workshop_core.common import publish_file
                publish_file(stage, path)
        except BaseException:
            tx.rollback()
            raise
    return {
        "guard": tx.last_check,
        "applied": bool(accepted),
        "anchor_kl": akl,
        "bridge": bridge_kind,
        "vision_audit_layers": audit["num_layers"],
        "circuit": circ_info,
        "targets": patch_metrics,
        "saved_lora": lora_info,
        "elapsed_s": round(time.time() - t0, 2),
    }
