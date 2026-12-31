"""Measure and apply low-rank edits with recoverable anchor checks.

The projection protects a selected subspace of input keys. With ridge or a
truncated basis, unrelated outputs can change. Metrics report both ideal and
storage-rounded behavior. A strict, conflicting constraint fails explicitly.
Callers own the model during the transaction. No other writer may edit it.
"""

from __future__ import annotations

import argparse
import math
from contextlib import contextmanager
import sys
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@torch.no_grad()
def _basis(K_preserve, energy_keep, ridge):
    if (
        K_preserve.ndim != 2
        or not K_preserve.is_floating_point()
        or K_preserve.shape[1] < 1
        or not 0 < energy_keep <= 1
        or not 0 <= ridge <= 1
        or not torch.isfinite(K_preserve).all()
    ):
        raise ValueError(
            "Expected finite floating keys [count,width], 0 < energy <= 1 and 0 <= ridge <= 1"
        )
    # Thin SVD on keys avoids a width x width covariance for large MLPs.
    K = K_preserve.detach().double()
    d = K.shape[1]
    rank = n = 0
    V = K[:0]
    captured = 1.0
    if len(K):
        _, s, vh = torch.linalg.svd(K, full_matrices=False)
        rank = int((s > max(K.shape) * torch.finfo(s.dtype).eps * s[0]).sum())
        if rank:
            e = (s[:rank] / s[0]).square().cumsum(0)
            n = rank if energy_keep == 1 else min(rank, 1 + int((e < energy_keep * e[-1]).sum()))
            V = vh[:n]
            captured = float(e[n - 1] / e[-1])
    return V, dict(
        in_dim=d,
        key_rank=rank,
        preserved_rank=n,
        nullspace_dim=d - n,
        captured_energy=captured,
        soft=bool(ridge > 0 or n < rank),
        ridge=ridge,
    )


@torch.no_grad()
def compute_nullspace_projector(
    K_preserve: torch.Tensor, energy_keep: float = 0.995, ridge: float = 1e-4
):
    """Explicit compatibility API. alpha_edit_linear avoids this dense allocation."""
    V, info = _basis(K_preserve, energy_keep, ridge)
    P = torch.eye(V.shape[1], dtype=V.dtype, device=V.device)
    if len(V):
        P.addmm_(V.T, V, alpha=-(1.0 - ridge))
    return P.float(), info


@torch.no_grad()
def alpha_edit_linear(
    linear_mod: nn.Linear,
    K_preserve: torch.Tensor,
    k_edit: torch.Tensor,
    v_target: torch.Tensor,
    energy_keep: float = 0.995,
    ridge: float = 1e-4,
):
    """Return B, A so (W + B @ A) k approaches v_target. Bias is excluded.

    Hard preservation uses energy_keep=1 and ridge=0. A zero residual is
    feasible even for a key in the preserved span. Infeasible hard edits
    raise instead of silently falling back to unconstrained writes.
    """
    native = linear_mod.weight.detach()
    if native.ndim != 2 or not native.is_floating_point() or native.is_meta:
        raise ValueError("Expected a materialized floating matrix")
    if any(not t.is_floating_point() for t in (K_preserve, k_edit, v_target)):
        raise ValueError("Floating keys and targets required")
    K = K_preserve.detach().to(device=native.device, dtype=torch.float64)
    k = k_edit.detach().to(device=native.device, dtype=torch.float64).reshape(-1)
    v = v_target.detach().to(device=native.device, dtype=torch.float64).reshape(-1)
    if (
        native.shape != (len(v), len(k))
        or K.ndim != 2
        or K.shape[1] != len(k)
        or not all(torch.isfinite(t).all() for t in (k, v, native))
    ):
        raise ValueError("Shape or nonfinite key, target or weight")
    V, info = _basis(K, energy_keep, ridge)
    proj = k - (1.0 - ridge) * (V.T @ (V @ k))
    scale = float(k @ k)
    denom = float(proj @ k)
    # A row block at a time limits peak workspace on the host or accelerator.
    chunks = lambda: range(0, len(v), max(1, min(512, 4194304 // len(k))))
    nrows = chunks().step
    old = torch.cat([native[j : j + nrows].double() @ k for j in chunks()])
    err = v - old
    if not math.isfinite(denom) or not math.isfinite(scale):
        raise ValueError("Key magnitude out of range")
    if denom <= scale * max(1, len(k)) * 8 * torch.finfo(torch.float64).eps:
        if not torch.allclose(old, v, rtol=3e-7, atol=1e-9):
            raise ValueError("Target conflicts with the preserved subspace or zero key")
        a = torch.zeros_like(k)
        err = torch.zeros_like(v)
    else:
        a = proj / denom
    B, A = err.float().unsqueeze(1), a.float().unsqueeze(0)
    if not torch.isfinite(B).all() or not torch.isfinite(A).all():
        raise ValueError("Nonfinite correction")
    alpha = base = naive = effective = err2 = stored2 = 0.0
    d = float((K @ A[0].double()).square().sum())
    n = float((K @ (k / scale)).square().sum()) if scale else 0.0
    for j in chunks():
        s = slice(j, j + nrows)
        W = native[s]
        b = B[s]
        update = b @ A
        final = W + update.to(W.dtype)
        if not torch.isfinite(final).all():
            raise ValueError("Stored weights would overflow")
        wf = W.double()
        base += float((K @ wf.T).square().sum())
        alpha += d * float(b.double().square().sum())
        naive += n * float(err[s].square().sum())
        effective += float((K @ (final.double() - wf).T).square().sum())
        err2 += float(((wf + update.double()) @ k - v[s]).square().sum())
        stored2 += float((final.double() @ k - v[s]).square().sum())
    bn = max(1.0e-12, math.sqrt(base))
    vn = max(1.0e-12, float(v.norm()))
    return (
        B,
        A,
        dict(
            **info,
            relative_key_room=denom / scale if scale else 0.0,
            edit_rel_err=math.sqrt(err2) / vn,
            stored_edit_rel_err=math.sqrt(stored2) / vn,
            alpha_preserve_drift=math.sqrt(alpha) / bn,
            stored_preserve_drift=math.sqrt(effective) / bn,
            naive_preserve_drift=math.sqrt(naive) / bn,
            collateral_reduction_x=round(math.sqrt(naive) / (math.sqrt(alpha) + bn * 1.0e-12), 1),
        ),
    )


@torch.no_grad()
def directional_concept_erasure(
    linear_mod: nn.Linear,
    bad_dir: torch.Tensor,
    strength: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Closed-form rank-1 orthogonal erasure of output direction `bad_dir`:
        Delta_W = -strength * outer(u, W^T @ u)
    Returns `(lora_B [out, 1], lora_A [1, in])`.
    """
    W = linear_mod.weight.detach().float()
    u = F.normalize(bad_dir.detach().float().to(W.device).reshape(-1), dim=0)
    proj = torch.mv(W.T, u)  # [in]
    lora_B = (-strength * u).unsqueeze(1)
    lora_A = proj.unsqueeze(0)
    return lora_B, lora_A


@contextmanager
def _evaluation(model):
    modes = [(m, m.training) for m in model.modules()]
    try:
        model.eval()
        yield
    finally:
        for m, mode in modes:
            m.training = mode


def _float_logits(z):
    if (
        not torch.is_tensor(z)
        or not z.is_floating_point()
        or not z.numel()
        or z.ndim < 1
        or z.shape[-1] < 2
    ):
        raise ValueError("Expected nonempty logits [...,classes]")
    out = z.detach().float().clone()
    if not torch.isfinite(out).all():
        raise ValueError("Nonfinite anchor score")
    return out


def anchor_check(before, after, accepted_ids=None):
    """Per-case KL and exact transition IDs, including equivalent acceptable top answers."""
    if before.shape != after.shape or before.device != after.device:
        raise ValueError("Anchor rows changed")
    left = before.reshape(-1, before.shape[-1])
    right = after.reshape_as(left)
    lp = F.log_softmax(left, dim=-1)
    lq = F.log_softmax(right, dim=-1)
    kl = (lp.exp() * (lp - lq)).sum(-1).clamp_min_(0.0)
    if not torch.isfinite(kl).all():
        raise ValueError("Invalid anchor KL")
    a = left.argmax(1).tolist()
    b = right.argmax(1).tolist()
    changed = [i for i, (u, v) in enumerate(zip(a, b)) if u != v]
    lost = []
    fixed = []
    equivalent = []
    if accepted_ids is not None:
        if len(accepted_ids) != len(a):
            raise ValueError("Need an accept set per anchor row")
        for i, options in enumerate(accepted_ids):
            group = set(options)
            if not group or any(type(j) is not int or not 0 <= j < left.shape[-1] for j in group):
                raise ValueError("Invalid acceptable class")
            if a[i] in group:
                if b[i] not in group:
                    lost.append(i)
                elif a[i] != b[i]:
                    equivalent.append(i)
            elif b[i] in group:
                fixed.append(i)
    return dict(
        rows=len(a),
        mean=float(kl.mean()),
        peak=float(kl.max()),
        worst=int(kl.argmax()),
        changed=changed,
        lost=lost,
        fixed=fixed,
        equivalent=equivalent,
    )


def exclusive_weight(model, parameter):
    """Fail if a second parameter or buffer aliases even one target storage."""
    if parameter.is_meta or not parameter.numel() or parameter.layout != torch.strided:
        raise ValueError("Expected a nonempty materialized linear weight")
    place = parameter.untyped_storage().data_ptr()
    aliases = [
        value
        for collection in (model.named_parameters, model.named_buffers)
        for _, value in collection(remove_duplicate=False)
        if value.device == parameter.device
        and value.numel()
        and value.layout == torch.strided
        and value.untyped_storage().data_ptr() == place
    ]
    if len(aliases) != 1 or aliases[0] is not parameter:
        raise ValueError("Shared or unbound weight target")


class WeightPatchTransaction:
    """Exclusive edit of floating linear weights. Rollback copies original bytes.

    Holds one original CPU tensor per touched weight until discarded or
    rolled back. Reject shared storage to avoid double application.
    """

    def __init__(self, model):
        self.model = model
        self._patches = []
        self._applied = False
        self._before = []
        self._bindings = {}
        self.last_check = None

    def add_rank_k_patch(self, name, mod, lora_B, lora_A):
        if (
            self._applied
            or not name
            or not isinstance(name, str)
            or any(n == name for n, *_ in self._patches)
        ):
            raise ValueError("Duplicate, empty or late patch")
        if (
            not isinstance(mod, nn.Linear)
            or not any(m is mod for m in self.model.modules())
            or mod.weight.is_meta
            or not mod.weight.is_floating_point()
        ):
            raise ValueError("Expected a materialized floating linear module in this model")
        if (
            lora_A.ndim != 2
            or lora_B.ndim != 2
            or lora_A.shape[0] == 0
            or lora_B.shape[1] != lora_A.shape[0]
            or mod.weight.shape != (lora_B.shape[0], lora_A.shape[1])
            or not lora_A.is_floating_point()
            or not lora_B.is_floating_point()
        ):
            raise ValueError("Rank or shape mismatch")
        B, A = (
            t.detach().to(device="cpu", dtype=torch.float32, copy=True).contiguous()
            for t in (lora_B, lora_A)
        )
        if not torch.isfinite(B).all() or not torch.isfinite(A).all():
            raise ValueError("Invalid correction")
        self._patches.append((name, mod, B, A))
        self._bindings[name] = mod.weight

    @torch.no_grad()
    def apply(self):
        if self._applied:
            return
        if not self._patches:
            raise ValueError("Empty transaction")
        seen = set()
        before = []
        for name, mod, B, A in self._patches:
            p = mod.weight
            if self._bindings[name] is not p:
                raise ValueError("Target replaced before application")
            exclusive_weight(self.model, p)
            key = (p.device, p.untyped_storage().data_ptr())
            if (
                key in seen
                or not p.is_floating_point()
                or p.is_meta
                or p.shape != (B.shape[0], A.shape[1])
                or not torch.isfinite(p).all()
            ):
                raise ValueError("Invalid, nonfinite or shared target")
            seen.add(key)
            before.append((p, p.detach().to("cpu", copy=True)))
        self._before = before
        self._applied = True
        try:
            for _, mod, B, A in self._patches:
                p = mod.weight
                with torch.autocast(device_type=p.device.type, enabled=False):
                    change = (B.to(p.device) @ A.to(p.device)).to(p.dtype)
                    if not torch.isfinite(change).all():
                        raise ValueError("Low precision overflow")
                    p.add_(change)
                    if not torch.isfinite(p).all():
                        raise ValueError("Stored weight overflow")
        except BaseException:
            self.rollback()
            raise

    def stage_applied(self,project,**settings):
        """Verify this live patch against a portable project, then persist its effect."""
        from workshop_core.bridge import stage_transaction
        return stage_transaction(self,project,**settings)

    @torch.no_grad()
    def rollback(self):
        if not self._applied:
            return
        for p, source in self._before:
            p.copy_(source)
        self._applied = False
        self._before = []

    @torch.no_grad()
    def commit_with_kl_guard(
        self,
        anchor_logits_fn,
        max_anchor_kl=0.05,
        *,
        max_case_kl=None,
        accepted_ids=None,
        chain=None,
        label="transaction",
    ):
        """An accepted edit stays live. A refused edit, invalid score or exception restores every target."""
        if self._applied:
            raise RuntimeError("Transaction already applied")
        if max_anchor_kl is None or any(
            not math.isfinite(v) or v < 0 for v in (max_anchor_kl, max_case_kl) if v is not None
        ):
            raise ValueError("Invalid KL limit")
        self.last_check = None
        keep = False
        try:
            with _evaluation(self.model):
                ref = _float_logits(anchor_logits_fn(self.model))
                before = chain.baseline(self.model) if chain else None
                self.apply()
                check = anchor_check(ref, _float_logits(anchor_logits_fn(self.model)), accepted_ids)
                self.last_check = check
                allowed = (
                    check["mean"] <= max_anchor_kl
                    and (max_case_kl is None or check["peak"] <= max_case_kl)
                    and not check["lost"]
                )
                if chain:
                    report = chain.assess(self.model, before, label, limits=allowed)
                    check["chain"] = report
                    allowed = report["accepted"]
            keep = allowed
            return keep, check["mean"]
        finally:
            if not keep:
                self.rollback()

    def save_patch(self, path):
        payload = {name: {"lora_B": B, "lora_A": A} for name, _, B, A in self._patches}
        with open(path, "xb") as f:
            torch.save(payload, f)


def verify() -> bool:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(2026)
    print(f"\n=== AlphaEdit Nullspace Surgical Weight Editor Verification ({device}) ===")

    # 1. Exact AlphaEdit vs Naive Edit on a 512->512 Linear layer with 128 preserved keys!
    lin = nn.Linear(512, 512, bias=False).to(device)
    K_preserve = torch.randn(128, 512, device=device)
    # k_edit has components both inside and outside K_preserve (realistic correlated key!)
    k_edit = 0.5 * K_preserve[0] + 0.5 * K_preserve[1] + torch.randn(512, device=device)
    v_target = torch.randn(512, device=device) * 3.0

    lB, lA, m = alpha_edit_linear(lin, K_preserve, k_edit, v_target, energy_keep=0.9999, ridge=0.0)
    ok_alpha = (
        m["edit_rel_err"] < 1e-5
        and m["alpha_preserve_drift"] < 1e-4
        and m["collateral_reduction_x"] > 1000.0
    )
    print(
        f"  [1] AlphaEdit vs Naive : edit_err={m['edit_rel_err']:.1e} | "
        f"alpha_drift={m['alpha_preserve_drift']:.1e} vs naive_drift={m['naive_preserve_drift']:.3f} "
        f"({m['collateral_reduction_x']:.0f}x less collateral damage!) {'OK' if ok_alpha else 'FAIL'}"
    )

    # 2. Directional concept erasure: verify exact 0.0 output along bad_dir!
    bad_dir = F.normalize(torch.randn(512, device=device), dim=0)
    eB, eA = directional_concept_erasure(lin, bad_dir, strength=1.0)
    W_erased = lin.weight.data + torch.matmul(eB, eA)
    x_test = torch.randn(32, 512, device=device)
    e_before = float(((x_test @ lin.weight.data.T) @ bad_dir).abs().max().item())
    e_after = float(((x_test @ W_erased.T) @ bad_dir).abs().max().item())
    ok_erase = e_after < 1e-5 and e_before > 0.5
    print(
        f"  [2] Directional Erasure: bad_dir max projection {e_before:.3f} -> {e_after:.1e} {'OK' if ok_erase else 'FAIL'}"
    )

    # 3. Transactional KL Guard: accepts clean AlphaEdit (KL ~ 0) AND auto-rolls back destructive edit!
    toy = nn.Sequential(lin).to(device).eval()
    anchor_fn = lambda m: m(K_preserve)

    tx_good = WeightPatchTransaction(toy)
    tx_good.add_rank_k_patch("0", lin, lB, lA)
    accepted, kl_good = tx_good.commit_with_kl_guard(anchor_fn, max_anchor_kl=0.01)
    tx_good.rollback()  # restore cleanly

    tx_bad = WeightPatchTransaction(toy)
    tx_bad.add_rank_k_patch(
        "0",
        lin,
        torch.randn(512, 4, device=device) * 2.0,
        torch.randn(4, 512, device=device) * 2.0,
    )
    W_snap = lin.weight.data.clone()
    rejected, kl_bad = tx_bad.commit_with_kl_guard(anchor_fn, max_anchor_kl=0.01)
    rollback_diff = float((lin.weight.data - W_snap).abs().max().item())

    ok_tx = (
        (accepted is True)
        and (kl_good < 1e-5)
        and (rejected is False)
        and (kl_bad > 0.5)
        and (rollback_diff < 1e-5)
    )
    print(
        f"  [3] KL-Guarded Transaction: good_edit=(accepted={accepted}, KL={kl_good:.1e}) | "
        f"bad_edit=(accepted={rejected}, KL={kl_bad:.2f}, rollback_diff={rollback_diff:.1e}) {'OK' if ok_tx else 'FAIL'}"
    )
    return ok_alpha and ok_erase and ok_tx


def main():
    ap = argparse.ArgumentParser(description="AlphaEdit Nullspace Surgical Weight Editor")
    ap.add_argument("--verify", action="store_true")
    ap.parse_args()
    sys.exit(0 if verify() else 1)


if __name__ == "__main__":
    main()
