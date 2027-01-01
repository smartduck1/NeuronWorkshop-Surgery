#!/usr/bin/env python3
"""Forward WSP. Static profiling, protected reduced-rank regression and Inkling fusion.
See WSP_GUIDE.md for the objective, assumptions and scope of diagnostics.
"""

import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, List

import torch
from safetensors.torch import load_file, save_file

from wsp_factors import (
    PORTS,
    combine,
    factors,
    metadata,
    new_file,
    norm,
    pairs,
    project,
    split_svd,
    thin_svd,
)


@dataclass
class LayerProfile:
    name: str
    shape: List[int]
    rho_outlier: float  # max|W| / med|W|
    eta_row_norm: float  # max_i ||W_i||_2 / med_j ||W_j||_2
    sigma_max: float  # top singular value
    eff_rank: float  # exp(entropy(s^2))
    fro_norm: float
    trust_scale: float  # 0.25..1.0 safe step multiplier derived from outlier ratios
    status: str  # "SAFE_SURGICAL" | "MODERATE_OUTLIER" | "FRAGILE_OUTLIER"


class StaticLayerProfiler:
    """Stage 1 of Forward WSP: zero-pass static matrix geometry profiling."""

    @staticmethod
    @torch.no_grad()
    def profile_matrix(name: str, W: torch.Tensor, *, spectrum=None) -> LayerProfile:
        Wf = W.float()
        if Wf.numel() == 0 or Wf.ndim == 0 or not torch.isfinite(Wf).all():
            raise ValueError(f"Invalid matrix {name}")
        if Wf.ndim != 2:
            Wf = Wf.reshape(Wf.shape[0], -1)
        abs_w = Wf.abs().flatten()
        nz = abs_w[abs_w > 1e-12]
        med_abs = float(nz.median().item()) if nz.numel() > 0 else 1e-12
        max_abs = float(abs_w.max().item()) if abs_w.numel() > 0 else 0.0
        rho = max_abs / max(med_abs, 1e-12)

        row_norms = Wf.norm(dim=-1)
        nz_r = row_norms[row_norms > 1e-12]
        med_r = float(nz_r.median().item()) if nz_r.numel() > 0 else 1e-12
        max_r = float(row_norms.max().item()) if row_norms.numel() > 0 else 0.0
        eta = max_r / max(med_r, 1e-12)

        # Never silently substitute a top-left crop for the spectrum.
        sv = torch.linalg.svdvals(Wf) if spectrum is None else spectrum
        smax = float(sv[0].item()) if sv.numel() > 0 else 0.0
        s2 = sv * sv
        tot = float(s2.sum().item())
        if tot > 1e-18:
            p = (s2 / tot).clamp(min=1e-18)
            erank = math.exp(float(-(p * p.log()).sum().item()))
        else:
            erank = 0.0
        fro = float(Wf.norm().item())

        if rho > 45.0 or eta > 5.0:
            status, trust = "FRAGILE_OUTLIER", 0.30
        elif rho > 20.0 or eta > 2.5:
            status, trust = "MODERATE_OUTLIER", 0.65
        else:
            status, trust = "SAFE_SURGICAL", 1.00

        return LayerProfile(
            name=name,
            shape=[int(Wf.shape[0]), int(Wf.shape[1])],
            rho_outlier=round(rho, 2),
            eta_row_norm=round(eta, 2),
            sigma_max=round(smax, 4),
            eff_rank=round(erank, 2),
            fro_norm=round(fro, 4),
            trust_scale=trust,
            status=status,
        )

    @classmethod
    def profile_lora_bundle(cls, bundle_path: str) -> Dict[str, Any]:
        t0 = time.perf_counter()
        sd = load_file(bundle_path)
        bases = pairs(sd)
        if not bases:
            raise ValueError("No recognized LoRA pairs")
        profiles = []
        counts = {"SAFE_SURGICAL": 0, "MODERATE_OUTLIER": 0, "FRAGILE_OUTLIER": 0}
        for b, keys in bases.items():
            A, B = factors(sd, keys)
            sv = thin_svd(A, B)[1]
            prof = cls.profile_matrix(b, B.float() @ A.float(), spectrum=sv)
            profiles.append(asdict(prof))
            counts[prof.status] += 1
        return {
            "bundle": bundle_path,
            "num_modules": len(profiles),
            "counts": counts,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "profiles": profiles,
        }


class ProtectedFisherGate:
    """Protect principal directions of the supplied Gram, not necessarily a Fisher."""

    def __init__(self, dim_in, energy_keep=0.96, damping=1e-4):
        if dim_in < 1 or not 0 < energy_keep <= 1:
            raise ValueError("Use positive dimensions and energy in (0,1]")
        self.dim_in, self.energy_keep, self.damping = dim_in, energy_keep, damping
        self.V_prot = self.lam_prot = None

    def _set(self, vals, vecs):
        # A full-rank constraint is valid and must leave zero free directions.
        tol = torch.finfo(vals.dtype).eps * max(vecs.shape) * vals[0]
        n = int((vals > tol).sum())
        if n:
            energy = vals[:n].cumsum(0) / vals[:n].sum()
            k = n if self.energy_keep == 1 else min(n, 1 + int((energy < self.energy_keep).sum()))
            self.V_prot = vecs[:, :k].contiguous()
            self.lam_prot = vals[:k].contiguous()
        else:
            k = 0
            self.V_prot = self.lam_prot = None
        return dict(
            k_prot=k,
            dim_in=self.dim_in,
            free_dims=self.dim_in - k,
            captured_energy=min(1.0, float(energy[k - 1])) if k else 0.0,
        )

    @torch.no_grad()
    def fit_from_covariance(self, sigma_prot):
        s = sigma_prot.detach().double().cpu()
        if s.shape != (self.dim_in, self.dim_in) or not torch.isfinite(s).all():
            raise ValueError("Expected finite square covariance")
        e, v = torch.linalg.eigh((s + s.T) / 2)
        if e[0] < -1e-8 * e.abs().max():
            raise ValueError("Expected a positive semidefinite covariance")
        return self._set(e.flip(0).clamp_min(0), v.flip(1))

    @torch.no_grad()
    def fit_from_rows(self, rows, weights=None):
        x = rows.detach().double().cpu()
        if x.ndim != 2 or x.shape[1] != self.dim_in or not len(x) or not torch.isfinite(x).all():
            raise ValueError("Invalid protected rows")
        if weights is not None:
            w = weights.detach().double().cpu()
            if w.shape != (len(x),) or (w < 0).any() or not torch.isfinite(w).all():
                raise ValueError("Invalid row weights")
            x = x * w.sqrt()[:, None]
        _, sv, vh = torch.linalg.svd(x, full_matrices=False)
        return self._set(sv.square(), vh.T)

    @torch.no_grad()
    def project_delta(self, dW):
        if dW.ndim != 2 or dW.shape[1] != self.dim_in or not torch.isfinite(dW).all():
            raise ValueError("Invalid delta")
        if self.V_prot is None:
            return dW, 0.0
        v = self.V_prot.to(dW.device)
        result = project(dW.double(), v)
        if result.norm() <= dW.double().norm() * 1e-13:
            result.zero_()
        result = result.to(dW.dtype).contiguous()
        return result, float((result.double() @ v).norm() / result.double().norm().clamp_min(1e-30))


class RecursiveRidgePatcher:
    """Fit a rank-bounded patch using exponentially discounted batch statistics.

    Solve inside the allowed subspace. Truncate the whitened cross-moment, so
    the rank budget minimizes regularized output error on observed activations.
    """

    def __init__(self, dim_in, dim_out, ridge_lambda=1e-2, gamma=0.98):
        if min(dim_in, dim_out) < 1 or not 0 < gamma <= 1 or not 0 < ridge_lambda < math.inf:
            raise ValueError("Expected positive dimensions, finite ridge > 0 and gamma in (0,1]")
        self.dim_in, self.dim_out = dim_in, dim_out
        self.ridge_lambda, self.gamma = float(ridge_lambda), float(gamma)
        self.G = torch.zeros(dim_in, dim_in, dtype=torch.float64)
        self.M = torch.zeros(dim_in, dim_out, dtype=torch.float64)
        self.n_obs = 0

    @torch.no_grad()
    def observe(self, X, Y_delta, weights=None):
        x, y = (t.detach().cpu().double() for t in (X, Y_delta))
        if x.ndim != 2 or not len(x) or x.size(1) != self.dim_in or y.shape != (len(x), self.dim_out):
            raise ValueError("Expected aligned nonempty input and output rows")
        if weights is not None:
            w = weights.detach().cpu().double()
            if w.shape != (len(x),) or (w < 0).any() or not w.sum() > 0:
                raise ValueError("Expected nonnegative observation weights with positive total")
            x, y = x * w.sqrt()[:, None], y * w.sqrt()[:, None]
        g = torch.addmm(self.G, x.T, x, beta=self.gamma)
        m = torch.addmm(self.M, x.T, y, beta=self.gamma)
        if not torch.isfinite(g).all() or not torch.isfinite(m).all():
            raise ValueError("Nonfinite observation or accumulator")
        self.G, self.M = g, m
        self.n_obs += len(x)

    @torch.no_grad()
    def solve_patch(self, fisher_gate=None, max_rank=16):
        if max_rank < 1 or not self.n_obs:
            raise ValueError("Positive rank and observations required")
        t0 = time.perf_counter()
        g, m = self.G, self.M
        v = None
        if fisher_gate is not None:
            if fisher_gate.dim_in != self.dim_in:
                raise ValueError("Protection dimension mismatch")
            v = fisher_gate.V_prot
        if v is not None:
            if v.shape[1] == self.dim_in:
                raise ValueError("All input directions are protected")
            g = project(project(g, v).T, v)
            m = project(m.T, v).T
        # Gp + lambda I = L L^T. Best rank-k fit is L^-T [L^-1 Mp]_k.
        L = torch.linalg.cholesky(
            (g + g.T) / 2 + self.ridge_lambda * torch.eye(self.dim_in, dtype=g.dtype)
        )
        z = torch.linalg.solve_triangular(L, m, upper=False)
        u, s, vh = torch.linalg.svd(z, full_matrices=False)
        k = min(max_rank, int((s > 1e-12 * s[0]).sum()))
        if k == 0 or (
            v is not None and z.norm() < 1e-13 * self.M.norm() / math.sqrt(self.ridge_lambda)
        ):
            raise ValueError("No usable signal outside the protected subspace")
        a = torch.linalg.solve_triangular(L.T, u[:, :k] * s[:k].sqrt(), upper=True).T
        if v is not None:
            a = project(a, v)
        A, B = a.float().contiguous(), (vh[:k].T * s[:k].sqrt()).float().contiguous()
        stored = (A.double(), B.double())
        size = norm(stored)
        if not math.isfinite(size) or size == 0:
            raise ValueError("Unrepresentable patch")
        leak = 0.0 if v is None else norm((stored[0] @ v, stored[1])) / size
        return (
            A,
            B,
            dict(
                solve_ms=round((time.perf_counter() - t0) * 1000, 2),
                n_obs=self.n_obs,
                rank=k,
                dW_fro=size,
                fisher_leakage=leak,
                retained_energy=float(s[:k].square().sum() / s.square().sum()),
            ),
        )

    def save_state(self, path):
        meta = {
            k: str(getattr(self, k)) for k in ("dim_in", "dim_out", "n_obs", "ridge_lambda", "gamma")
        }
        meta["format"] = "wsp-ridge-v2"
        with new_file(path) as tmp:
            save_file({"G": self.G, "M": self.M}, tmp, metadata=meta)

    @classmethod
    def load_state(cls, path):
        meta, sd = metadata(path), load_file(path)
        obj = cls(
            int(meta["dim_in"]),
            int(meta["dim_out"]),
            float(meta.get("ridge_lambda", "0.01")),
            float(meta.get("gamma", "0.98")),
        )
        if any(
            sd[k].shape != getattr(obj, k).shape or not torch.isfinite(sd[k]).all()
            for k in ("G", "M")
        ):
            raise ValueError("Invalid statistics")
        obj.G, obj.M, obj.n_obs = sd["G"].double(), sd["M"].double(), int(meta["n_obs"])
        if obj.n_obs < 0 or not torch.allclose(obj.G, obj.G.T):
            raise ValueError("Invalid covariance or count")
        return obj


@torch.no_grad()
def fwsp_fuse_reasoning_into_coding(
    coding_bundle_path: str,
    reasoning_bundle_path: str,
    out_path: str,
    inject_gain: float = 0.75,
    fisher_energy_keep: float = 0.97,
) -> Dict[str, Any]:
    """Fuse common Inkling adapters. Preserve the coding product plus a separate
    compressed residual to avoid undoing protection by truncating the entire sum."""
    from wsp_surgery_toolkit import OrthogonalPortCalibrator, SurgeryDiffVerifier

    t0 = time.perf_counter()
    sd_c, sd_r = load_file(coding_bundle_path), load_file(reasoning_bundle_path)
    pc, pr = pairs(sd_c), pairs(sd_r)
    bases = sorted(pc.keys() & pr.keys())
    if (
        not math.isfinite(inject_gain)
        or not bases
        or not all(k in sd_c for k in PORTS)
        or any(not pc[b][0].endswith(".lora_A") for b in bases)
    ):
        raise ValueError("Expected a finite gain and matching Inkling bundles with embedded ports")
    if not all(torch.isfinite(v).all() for sd in (sd_c, sd_r) for v in sd.values()):
        raise ValueError("Non-finite input")
    out_sd, fuse_log = dict(sd_c), {}
    for b in bases:
        code, reason = factors(sd_c, pc[b]), factors(sd_r, pr[b])
        Ac, Bc = code
        if Ac.size(1) != reason[0].size(1) or Bc.size(0) != reason[1].size(0):
            raise ValueError("Mismatched dimensions for " + b)
        if inject_gain == 0 or all(torch.equal(x, y) for x, y in zip(code, reason)):
            continue
        diff_pair = combine((1.0, reason), (-1.0, code))
        diff_norm = norm(diff_pair)
        if diff_norm < 1e-10:
            continue
        _, Sc, Vhc = thin_svd(*code)
        prof = StaticLayerProfiler.profile_matrix(b, Bc.float() @ Ac.float(), spectrum=Sc)
        gate = ProtectedFisherGate(Ac.size(1), fisher_energy_keep)
        info = gate.fit_from_rows(Vhc, weights=Sc.square())
        safe_a, _ = gate.project_delta(diff_pair[0])
        u, sv, vh = thin_svd(safe_a, diff_pair[1])
        keep = min(8, int((sv > max(1e-12, 1e-9 * diff_norm)).sum()))
        if not keep:
            continue
        add_a, add_b = split_svd(u, sv, vh, keep)
        ak, bk = pc[b]
        # Leave the original rows bit-identical. Check the added product after casting.
        add_a = add_a.to(sd_c[ak].dtype)
        add_b = (inject_gain * prof.trust_scale * add_b).to(sd_c[bk].dtype)
        out_sd[ak] = torch.cat([sd_c[ak], add_a], 0)
        out_sd[bk] = torch.cat([sd_c[bk], add_b], 1)
        stored = (add_a.double(), add_b.double())
        leak = (
            0.0
            if gate.V_prot is None
            else norm((stored[0] @ gate.V_prot, stored[1])) / max(norm(stored), 1e-30)
        )
        if leak > 1e-5 or not torch.isfinite(add_b).all() or not torch.isfinite(add_a).all():
            raise ValueError(f"Stored patch failed protection on {b}")
        fuse_log[b] = dict(
            status=prof.status,
            rho=prof.rho_outlier,
            eta=prof.eta_row_norm,
            trust_scale=prof.trust_scale,
            k_prot=info["k_prot"],
            diff_norm=diff_norm,
            safe_orth_norm=float(sv.norm()),
            fisher_leak=leak,
            final_rank=out_sd[ak].size(0),
        )
    port_rep = OrthogonalPortCalibrator.recalibrate_ports_zero_crosstalk(out_sd) if fuse_log else {}
    meta = metadata(coding_bundle_path)
    meta.update(inject_gain=str(inject_gain), fwsp_recipe="protected-residual-v2")
    with new_file(out_path) as tmp:
        save_file(out_sd, tmp, metadata=meta)
        diff = SurgeryDiffVerifier.verify_diff(coding_bundle_path, tmp)
    return {
        "out_path": out_path,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "modules_fused": len(fuse_log),
        "certificate": diff["certificate"],
        "port_ortho_err": diff["port_ortho_err"],
        "port_crosstalk_after": diff["port_crosstalk_after"],
        "port_calibration": port_rep,
        "modules": fuse_log,
    }


def _self_test() -> Dict[str, Any]:
    """CPU self-test of FWSP Stage 1 Profiler, ProtectedFisherGate, and RecursiveRidgePatcher."""
    torch.manual_seed(42)
    D_in, D_out = 128, 64
    X_prot = torch.randn(32, D_in)
    X_new = torch.randn(16, D_in)
    Y_target = torch.randn(16, D_out)

    gate = ProtectedFisherGate(dim_in=D_in, energy_keep=1.0)
    g_info = gate.fit_from_rows(X_prot)

    patcher = RecursiveRidgePatcher(dim_in=D_in, dim_out=D_out, ridge_lambda=1e-2)
    patcher.observe(X_new[:8], Y_target[:8])
    patcher.observe(X_new[8:], Y_target[8:])
    A, B, p_stats = patcher.solve_patch(fisher_gate=gate, max_rank=16)
    dW = B @ A
    prot_drift = float((X_prot @ dW.T).norm().item() / (X_prot.norm().item() + 1e-12))
    if prot_drift > 1e-5 or p_stats["fisher_leakage"] > 1e-5 or not torch.isfinite(dW).all():
        raise RuntimeError("Protected edit failed its numerical self-test")
    prof = StaticLayerProfiler.profile_matrix("self_test", dW)
    return {
        "self_test": "PASS",
        "gate_info": g_info,
        "patch_stats": p_stats,
        "protected_input_drift": float(f"{prot_drift:.2e}"),
        "profile": asdict(prof),
    }


if __name__ == "__main__":
    if "--self-test" in sys.argv or len(sys.argv) == 1:
        print(json.dumps(_self_test(), indent=2))
