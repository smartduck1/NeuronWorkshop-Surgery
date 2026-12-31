"""Detect repetition, numerical instability and excessive residual updates during a trial."""

from __future__ import annotations


from typing import Dict, List, Optional, Tuple

import torch

import torch.nn as nn

import torch.nn.functional as F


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
        self.register_buffer("v_exit", torch.zeros(hidden_size, dtype=torch.float32))
        self.register_buffer("v_spiral", torch.zeros(hidden_size, dtype=torch.float32))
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
        self, h_spiral: torch.Tensor, h_answer: torch.Tensor
    ) -> Dict[str, float]:
        """Closed-form difference-in-means + unit normalization (zero backprop!).
        h_spiral: [N1, D] hidden states captured during repetitive 'Wait, let me double check...' loops.
        h_answer: [N2, D] hidden states captured right as the model emits </think> / final answer.
        """
        m_sp = h_spiral.float().mean(dim=0)
        m_an = h_answer.float().mean(dim=0)
        diff = m_an - m_sp
        v_ex = diff / (diff.norm() + 1e-08)
        v_sp = m_sp / (m_sp.norm() + 1e-08)
        self.v_exit.copy_(v_ex.to(self.v_exit.device))
        self.v_spiral.copy_(v_sp.to(self.v_spiral.device))
        sep = float(F.cosine_similarity(m_sp.unsqueeze(0), m_an.unsqueeze(0)).item())
        return {"mean_cos_spiral_vs_answer": sep, "exit_norm": float(diff.norm().item())}

    @torch.no_grad()
    def check_and_steer(
        self, h_last: torch.Tensor, is_final_loop_pass: bool = True
    ) -> torch.Tensor:
        """Pure tensor check + zero-activation ReLU gate!
        h_last: [B, D] hidden state of the current token inside the looped block.
        Returns delta_h [B, D] — EXACT IEEE-754 zeros when healthy, steering nudge ONLY on spiral!
        """
        h_vec = h_last[0].detach().float()
        h_norm = F.normalize(h_vec, dim=0)
        if self._last_loop_h is not None:
            self.last_stasis_cos = float(torch.dot(h_norm, self._last_loop_h).item())
        self._last_loop_h = h_norm
        if not is_final_loop_pass:
            return torch.zeros_like(h_last)
        max_sim = 0.0
        if len(self._hist) >= 4:
            cand_hist = torch.stack(self._hist[:-3], dim=0)
            sims = torch.mv(cand_hist, h_norm)
            max_sim = float(sims.max().item())
        self._hist.append(h_norm)
        if len(self._hist) > self.window:
            self._hist.pop(0)
        sim_excess = float(F.relu(torch.tensor(max_sim - self.spiral_cos_thresh)).item())
        if sim_excess > 0.0:
            self._repeat_streak += 1
        else:
            self._repeat_streak = max(0, self._repeat_streak - 1)
        gate = float(
            F.relu(torch.tensor(float(self._repeat_streak - self.min_repeat_hits + 1)))
            .clamp_max(1.0)
            .item()
        )
        self.last_spiral_gate = gate
        if gate == 0.0:
            return torch.zeros_like(h_last)
        v_sp = self.v_spiral.to(device=h_last.device, dtype=h_last.dtype)
        v_ex = self.v_exit.to(device=h_last.device, dtype=h_last.dtype)
        proj_sp = torch.sum(h_last * v_sp, dim=-1, keepdim=True) * v_sp
        delta = (
            gate
            * self.steer_strength
            * (v_ex.unsqueeze(0) * h_last.norm(dim=-1, keepdim=True) * 0.25 - 0.5 * proj_sp)
        )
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
    diff = h_loop.float().mean(dim=0) - h_good.float().mean(dim=0)
    diff_dir = diff / (diff.norm() + 1e-08)
    col_scores = torch.mv(W.T, diff_dir)
    k_cols = min(top_cols, W.shape[1])
    top_idx = torch.topk(col_scores.abs(), k=k_cols).indices
    delta_W = torch.zeros_like(W)
    delta_W[:, top_idx] = -alpha * torch.outer(diff_dir, col_scores[top_idx])
    U, S, Vh = torch.linalg.svd(delta_W, full_matrices=False)
    r = min(rank, len(S))
    lora_B = U[:, :r] * S[:r].sqrt().unsqueeze(0)
    lora_A = S[:r].sqrt().unsqueeze(1) * Vh[:r, :]
    W_edited = (W + lora_B @ lora_A).to(W_orig.dtype)
    changed_frac = float(k_cols) / float(W.shape[1])
    recon_err = float((delta_W - lora_B @ lora_A).norm().item() / (delta_W.norm().item() + 1e-08))
    return (
        W_edited,
        lora_A,
        lora_B,
        {
            "cols_edited": k_cols,
            "col_fraction": changed_frac,
            "lora_rank": r,
            "svd_recon_err": recon_err,
            "delta_fro_norm": float(delta_W.norm().item()),
        },
    )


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
        if not has_bad and (not over_norm):
            return (hs, "ok")
        self.repair_count += 1
        out = torch.nan_to_num(hs.float(), nan=0.0, posinf=self.max_norm, neginf=-self.max_norm)
        n2 = out.norm(dim=-1, keepdim=True).clamp_min(1e-08)
        scale = torch.clamp(self.max_norm / n2, max=1.0)
        return ((out * scale).to(hs.dtype), "repaired_nan_spike" if has_bad else "repaired_spike")


class FastWeightStabilityWatchdog(nn.Module):
    """Guards active plastic fast weights (`W_fast`) against spectral/Frobenius blowup during
    long multi-turn self-updating inference. Exact no-op when `||W_fast||_F <= max_fro_norm`.
    """

    def __init__(self, max_fro_norm: float = 1000000.0):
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
