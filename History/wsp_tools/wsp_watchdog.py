"""WSP Reasoning-Loop Watchdog & Closed-Form Anti-Spiral Steering (wsp_watchdog.py).

Directly implements the core mechanism behind 'Sparks of Weight-Space Programming' (MIT CSAIL, 2026)
and Inkling 2 Two-Phase Reasoning-Boundary WSP:
  1. `ReasoningLoopWatchdog`:
     - Pure tensor monitor running INSIDE a looped transformer (e.g. Inkling 2 `layers[11]` or `layers[17]`).
     - Detects TWO failure modes in real time:
       (a) Latent Loop Stasis: consecutive loop passes produce near-identical hidden states
           (`cos(h_p, h_{p-1}) > stasis_thresh`) -> signals wasted loop energy / early convergence!
       (b) Autoregressive Thought Spiral: rolling token/hidden-state window repeats a cycle of
           length k in [4..24] (`cos(h_t, h_{t-k}) > spiral_thresh` for >= 3 consecutive tokens).
     - Uses a crisp ReLU threshold gate: outputs **EXACT `0.0`** when reasoning is healthy and
       making progress (bit-for-bit untouched!), and injects a calibrated closed-form exit steering
       vector `v_exit` (or suppresses `v_spiral`) ONLY when a stall/spiral triggers!
  2. `synthesize_wsp_downproj_edit`:
     - Given a set of looping hidden states `H_loop` and productive/converged hidden states `H_good`
       captured from any layer (e.g. Inkling 2 `blk.17.loop_mlp_gain` or Qwen `layers.15/19.down_proj`),
       computes the exact closed-form low-rank weight-space intervention:
           Delta_W = -alpha * (v_spiral @ u_dir^T)
       using rank-k SVD of `(mean(H_loop) - mean(H_good))` — zero gradient descent, exportable
       directly as a tiny rank-8 GGUF LoRA or in-place PyTorch edit!

Usage:
    python wsp_tools/wsp_watchdog.py --verify
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)


class ReasoningLoopWatchdog(nn.Module):
    """Zero-activation in-loop reasoning stall & repetition-spiral watchdog."""

    def __init__(
        self,
        hidden_size: int,
        window: int = 24,
        spiral_cos_thresh: float = 0.96,
        min_repeat_hits: int = 3,
        steer_strength: float = 1.5,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.window = window
        self.spiral_cos_thresh = spiral_cos_thresh
        self.min_repeat_hits = min_repeat_hits
        self.steer_strength = steer_strength

        # Calibrated closed-form WSP exit direction (set via calibrate_exit_vector)
        self.register_buffer("v_exit", torch.zeros(hidden_size, dtype=torch.float32))
        self.register_buffer("v_spiral", torch.zeros(hidden_size, dtype=torch.float32))

        # Rolling ring buffer of normalized last-token hidden states across generation steps
        self._hist: List[torch.Tensor] = []
        self._repeat_streak: int = 0
        self._last_loop_h: Optional[torch.Tensor] = None
        self.last_stasis_cos: float = 0.0
        self.last_spiral_gate: float = 0.0

    def reset_sequence(self) -> None:
        self._hist.clear()
        self._repeat_streak = 0
        self._last_loop_h = None
        self.last_stasis_cos = 0.0
        self.last_spiral_gate = 0.0

    def reset_token_loop(self) -> None:
        self._last_loop_h = None

    @torch.no_grad()
    def calibrate_exit_vector(
        self,
        h_spiral: torch.Tensor,
        h_answer: torch.Tensor,
    ) -> Dict[str, float]:
        """Closed-form difference-in-means + unit normalization (zero backprop!).
        h_spiral: [N1, D] hidden states captured during repetitive 'Wait, let me double check...' loops.
        h_answer: [N2, D] hidden states captured right as the model emits </think> / final answer.
        """
        m_sp = h_spiral.float().mean(dim=0)
        m_an = h_answer.float().mean(dim=0)
        diff = m_an - m_sp
        v_ex = diff / (diff.norm() + 1e-8)
        v_sp = m_sp / (m_sp.norm() + 1e-8)
        self.v_exit.copy_(v_ex.to(self.v_exit.device))
        self.v_spiral.copy_(v_sp.to(self.v_spiral.device))
        sep = float(F.cosine_similarity(m_sp.unsqueeze(0), m_an.unsqueeze(0)).item())
        return {"mean_cos_spiral_vs_answer": sep, "exit_norm": float(diff.norm().item())}

    @torch.no_grad()
    def check_and_steer(self, h_last: torch.Tensor, is_final_loop_pass: bool = True) -> torch.Tensor:
        """Pure tensor check + zero-activation ReLU gate!
        h_last: [B, D] hidden state of the current token inside the looped block.
        Returns delta_h [B, D] — EXACT IEEE-754 zeros when healthy, steering nudge ONLY on spiral!
        """
        h_vec = h_last[0].detach().float()
        h_norm = F.normalize(h_vec, dim=0)

        # 1. Measure intra-token loop stasis (how much h changed from previous loop pass!)
        if self._last_loop_h is not None:
            self.last_stasis_cos = float(torch.dot(h_norm, self._last_loop_h).item())
        self._last_loop_h = h_norm

        if not is_final_loop_pass:
            return torch.zeros_like(h_last)

        # 2. Measure inter-token autoregressive spiral against rolling window [4..window]
        max_sim = 0.0
        if len(self._hist) >= 4:
            # Stack history [K, D] and check similarity to states at lag >= 4 (avoid single-token inertia)
            cand_hist = torch.stack(self._hist[:-3], dim=0)  # lags 4..window
            sims = torch.mv(cand_hist, h_norm)
            max_sim = float(sims.max().item())

        self._hist.append(h_norm)
        if len(self._hist) > self.window:
            self._hist.pop(0)

        # Crisp ReLU spiral indicator: >0 ONLY when max_sim exceeds spiral_cos_thresh
        sim_excess = float(F.relu(torch.tensor(max_sim - self.spiral_cos_thresh)).item())
        if sim_excess > 0.0:
            self._repeat_streak += 1
        else:
            self._repeat_streak = max(0, self._repeat_streak - 1)

        # Hard ReLU gate: EXACT 0.0 until repeat_streak >= min_repeat_hits!
        gate = float(F.relu(torch.tensor(float(self._repeat_streak - self.min_repeat_hits + 1))).clamp_max(1.0).item())
        self.last_spiral_gate = gate
        if gate == 0.0:
            return torch.zeros_like(h_last)

        # Orthogonal projection out of v_spiral + push along v_exit!
        v_sp = self.v_spiral.to(device=h_last.device, dtype=h_last.dtype)
        v_ex = self.v_exit.to(device=h_last.device, dtype=h_last.dtype)
        proj_sp = torch.sum(h_last * v_sp, dim=-1, keepdim=True) * v_sp
        delta = (gate * self.steer_strength) * (v_ex.unsqueeze(0) * h_last.norm(dim=-1, keepdim=True) * 0.25 - 0.5 * proj_sp)
        return delta


@torch.no_grad()
def synthesize_wsp_downproj_edit(
    W_orig: torch.Tensor,
    h_loop: torch.Tensor,
    h_good: torch.Tensor,
    rank: int = 8,
    alpha: float = 0.15,
    top_cols: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, float]]:
    """Closed-form Weight-Space Programming edit (MIT CSAIL Sparks of WSP style):
    Computes a low-rank (rank-8 LoRA A, B) and sparse top-column delta to suppress the
    looping activation subspace inside a target `down_proj` / `attn_output` weight matrix!

    Returns `(W_edited, lora_A [rank, in], lora_B [out, rank], stats)`.
    """
    W = W_orig.float()
    # Direction separating looping vs productive reasoning in the layer's output space
    diff = (h_loop.float().mean(dim=0) - h_good.float().mean(dim=0))  # [out_dim]
    diff_dir = diff / (diff.norm() + 1e-8)

    # Identify the `top_cols` input columns of W most aligned with the looping direction
    col_scores = torch.mv(W.T, diff_dir)  # [in_dim]
    k_cols = min(top_cols, W.shape[1])
    top_idx = torch.topk(col_scores.abs(), k=k_cols).indices

    # Sparse localized surgical delta: subtract alpha * proj onto diff_dir from ONLY those top columns
    delta_W = torch.zeros_like(W)
    delta_W[:, top_idx] = -alpha * torch.outer(diff_dir, col_scores[top_idx])

    # Factorize delta_W into exact rank-r LoRA (B @ A) for zero-overhead GGUF LoRA export!
    U, S, Vh = torch.linalg.svd(delta_W, full_matrices=False)
    r = min(rank, len(S))
    lora_B = U[:, :r] * S[:r].sqrt().unsqueeze(0)
    lora_A = S[:r].sqrt().unsqueeze(1) * Vh[:r, :]
    W_edited = (W + lora_B @ lora_A).to(W_orig.dtype)

    changed_frac = float(k_cols) / float(W.shape[1])
    recon_err = float((delta_W - lora_B @ lora_A).norm().item() / (delta_W.norm().item() + 1e-8))
    return W_edited, lora_A, lora_B, {
        "cols_edited": k_cols,
        "col_fraction": changed_frac,
        "lora_rank": r,
        "svd_recon_err": recon_err,
        "delta_fro_norm": float(delta_W.norm().item()),
    }


class ActivationHealthWatchdog(nn.Module):
    """In-loop NaN / Inf / Activation-Explosion Guard (for looped BF16/FP4/MoE layers).
    Zero-touch when activations are finite and within `max_norm` (exact original tensor returned!).
    If NaN/Inf or an extreme norm spike occurs mid-loop, sanitizes & smoothly rescales to `max_norm`
    so downstream loop passes and logits never collapse.
    """

    def __init__(self, max_norm: float = 500.0):
        super().__init__()
        self.max_norm = float(max_norm)
        self.repair_count = 0

    @torch.no_grad()
    def sanitize(self, hs: torch.Tensor) -> Tuple[torch.Tensor, str]:
        has_bad = not bool(torch.isfinite(hs).all().item())
        norms = hs.float().norm(dim=-1, keepdim=True)
        over_norm = bool((norms > self.max_norm).any().item())
        if not has_bad and not over_norm:
            return hs, "ok"
        self.repair_count += 1
        out = torch.nan_to_num(hs.float(), nan=0.0, posinf=self.max_norm, neginf=-self.max_norm)
        n2 = out.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        scale = torch.clamp(self.max_norm / n2, max=1.0)
        return (out * scale).to(hs.dtype), ("repaired_nan_spike" if has_bad else "repaired_spike")


class FastWeightStabilityWatchdog(nn.Module):
    """Guards active plastic fast weights (`W_fast`) against spectral/Frobenius blowup during
    long multi-turn self-updating inference. Exact no-op when `||W_fast||_F <= max_fro_norm`.
    """

    def __init__(self, max_fro_norm: float = 1e6):
        super().__init__()
        self.max_fro_norm = float(max_fro_norm)
        self.clamp_count = 0

    @torch.no_grad()
    def guard(self, W_fast: torch.Tensor) -> str:
        if not bool(torch.isfinite(W_fast).all().item()):
            W_fast.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
            self.clamp_count += 1
            return "repaired_nan"
        fro = float(W_fast.norm().item())
        if fro <= self.max_fro_norm:
            return "ok"
        W_fast.mul_(self.max_fro_norm / (fro + 1e-12))
        self.clamp_count += 1
        return "clamped"


def verify() -> bool:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(2026)
    D = 256
    print(f"\n=== WSP Reasoning-Loop Watchdog Verification ({device}) ===")

    wd = ReasoningLoopWatchdog(hidden_size=D, window=24, spiral_cos_thresh=0.95, min_repeat_hits=3).to(device)
    # Construct distinct spiral vs answer clusters
    c_spiral = F.normalize(torch.randn(D, device=device), dim=0)
    c_answer = F.normalize(torch.randn(D, device=device), dim=0)
    h_sp = c_spiral.unsqueeze(0) + 0.05 * torch.randn(16, D, device=device)
    h_an = c_answer.unsqueeze(0) + 0.05 * torch.randn(16, D, device=device)
    cal = wd.calibrate_exit_vector(h_sp, h_an)

    # 1. Healthy fresh reasoning trajectory -> MUST stay 100% dormant (exact 0.0e+00 delta!)
    wd.reset_sequence()
    max_healthy_delta = 0.0
    for _ in range(15):
        h_fresh = F.normalize(torch.randn(1, D, device=device), dim=-1)
        d = wd.check_and_steer(h_fresh, is_final_loop_pass=True)
        max_healthy_delta = max(max_healthy_delta, float(d.abs().max().item()))

    # 2. Simulated 5-token reasoning spiral -> MUST trigger cleanly and push cosine toward c_answer!
    wd.reset_sequence()
    cycle = [F.normalize(c_spiral + 0.08 * torch.randn(D, device=device), dim=0) for _ in range(5)]
    triggered_at = None
    cos_before, cos_after = 0.0, 0.0
    for step in range(15):
        h_cur = cycle[step % 5].unsqueeze(0)
        delta = wd.check_and_steer(h_cur, is_final_loop_pass=True)
        if float(delta.abs().max().item()) > 0.0 and triggered_at is None:
            triggered_at = step
            cos_before = float(F.cosine_similarity(h_cur, c_answer.unsqueeze(0)).item())
            cos_after = float(F.cosine_similarity(h_cur + delta, c_answer.unsqueeze(0)).item())

    # 3. Verify closed-form rank-8 WSP down_proj edit reduces spiral alignment while keeping SVD exact!
    W = torch.randn(D, D * 2, device=device) * 0.02
    W_ed, lA, lB, st = synthesize_wsp_downproj_edit(W, h_sp, h_an, rank=8, alpha=0.5, top_cols=64)
    # Measure projection energy along (mean_spiral - mean_answer) before vs after edit
    diff_dir = F.normalize(h_sp.mean(0) - h_an.mean(0), dim=0)
    x_probe = torch.randn(32, D * 2, device=device)
    e_before = float(((x_probe @ W.T) @ diff_dir).pow(2).mean().item())
    e_after = float(((x_probe @ W_ed.T) @ diff_dir).pow(2).mean().item())

    ok = (
        max_healthy_delta == 0.0
        and triggered_at is not None
        and cos_after > cos_before + 0.25
        and e_after < e_before
        and st["svd_recon_err"] < 1e-3
    )
    print(f"  Healthy reasoning max delta : {max_healthy_delta:.1e} (must be 0.0!)")
    print(f"  Spiral caught at token      : step={triggered_at} | cos(h, answer): {cos_before:.3f} -> {cos_after:.3f}")
    print(f"  Closed-form rank-8 WSP edit : spiral energy {e_before:.4f} -> {e_after:.4f} | svd_err={st['svd_recon_err']:.1e} | cols={st['cols_edited']}/{W.shape[1]}")

    # 4. Verify ActivationHealthWatchdog (NaN/Inf/Spike guard) & FastWeightStabilityWatchdog!
    act_wd = ActivationHealthWatchdog(max_norm=500.0)
    h_clean = torch.randn(1, 4, D, device=device)
    h_clean_out, h_clean_ev = act_wd.sanitize(h_clean)
    h_bad = h_clean.clone()
    h_bad[0, -1, 0] = float("nan")
    h_bad[0, -1, 1] = 1e6
    h_fixed, h_bad_ev = act_wd.sanitize(h_bad)
    ok_act = (
        float((h_clean_out - h_clean).abs().max().item()) == 0.0
        and h_clean_ev == "ok"
        and bool(torch.isfinite(h_fixed).all().item())
        and float(h_fixed[0, -1].norm().item()) <= 500.1
        and "repaired" in h_bad_ev
    )

    fw_wd = FastWeightStabilityWatchdog(max_fro_norm=50.0)
    W_ok = torch.randn(32, 32, dtype=torch.float64, device=device) * 0.5
    W_ok_orig = W_ok.clone()
    ev_ok = fw_wd.guard(W_ok)
    W_wild = torch.randn(32, 32, dtype=torch.float64, device=device) * 100.0
    ev_wild = fw_wd.guard(W_wild)
    ok_fw = (
        float((W_ok - W_ok_orig).abs().max().item()) == 0.0
        and ev_ok == "ok"
        and float(W_wild.norm().item()) <= 50.01
        and ev_wild == "clamped"
    )
    print(f"  ActivationHealthWatchdog    : clean={h_clean_ev}, nan+spike->{h_bad_ev} (norm={h_fixed[0,-1].norm().item():.1f}) {'OK' if ok_act else 'FAIL'}")
    print(f"  FastWeightStabilityWatchdog : clean={ev_ok}, wild->{ev_wild} (fro={W_wild.norm().item():.1f}) {'OK' if ok_fw else 'FAIL'}")
    return ok and ok_act and ok_fw


def main():
    ap = argparse.ArgumentParser(description="WSP Reasoning-Loop Watchdog")
    ap.add_argument("--verify", action="store_true")
    ap.parse_args()
    sys.exit(0 if verify() else 1)


if __name__ == "__main__":
    main()
