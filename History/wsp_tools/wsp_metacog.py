"""Pass-Agreement Metacognition & Dynamic 3x Loop Controller (wsp_metacog.py).

Gives Inkling-2-Mini real-time **self-awareness of its own inner-loop convergence** and
**epistemic uncertainty**, coupled directly with Dual-Clock Thought Speed to control
adaptive looping dynamically:

  1. Intra-Loop Pass-Agreement Monitor (`PassAgreementMonitor`):
     - Tracks the hidden-state trajectory `h^(0) -> h^(1) -> h^(2)` inside Inkling-2's
       3x looped core (`layers 6..17`):
         * `step_cos`    : cosine similarity between consecutive loop passes `cos(h^(p), h^(p-1))`
         * `rel_delta`   : relative movement `||h^(p) - h^(p-1)|| / ||h^(p-1)||`
         * `osc_score`   : detects Pass 0 <-> Pass 2 ping-pong oscillation (`cos(h^2, h^0) > cos(h^2, h^1)`)!
         * `entropy_norm`: normalized logit uncertainty in [0, 1] (when `lm_head` probe available)
  2. DSL-Compiled Dynamic Loop Controller (`build_loop_controller_dsl` via `wsp_compiler`):
     - Compiles exact zero-cancellation decision gates into neural weights:
         * `g_early_exit`    : Pass 0->1 already converged (`rel_delta < 0.08`) AND low uncertainty
                               -> SKIP Pass 2 (saves ~30% compute on easy tokens on 16 GB RTX 5000!)
         * `g_extra_loop`    : Pass 2 still moving (`rel_delta >= 0.20`) AND budget remaining AND
                               thought speed is NOT stalled -> run Pass 3 / 4 for harder reasoning!
         * `g_uncertain_hedge`: Oscillating OR high divergence at budget limit -> raise epistemic
                               uncertainty gate (double-check or hedge instead of hallucinating!)

Usage:
    python wsp_tools/wsp_metacog.py --verify
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from wsp_tools.wsp_compiler import CircuitGraph, CompiledCircuit

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)


def build_loop_controller_dsl() -> CompiledCircuit:
    """Compile the Metacognitive Dynamic Loop Controller into exact zero-cancellation weights!

    Inputs [5]:
      0: `rel_delta`    (||h^(p) - h^(p-1)|| / ||h^(p-1)||, >= 0)
      1: `osc_flag`     (1.0 if h^(p) is bouncing back toward h^(p-2), else 0.0)
      2: `uncertainty`  (normalized epistemic uncertainty in [0, 1])
      3: `budget_frac`  (inner-loop / thinking budget consumed in [0, 1])
      4: `slow_stall`   (1.0 if Dual-Clock thought speed is bottlenecked/stalled, else 0.0)

    Outputs [3]:
      0: `g_early_exit`     (converged & confident -> safe to skip remaining loop passes!)
      1: `g_extra_loop`     (diverging/uncertain & budget open & not stalled -> request extra pass!)
      2: `g_uncertain_hedge` (oscillating or still diverging near budget limit -> hedge/verify!)
    """
    g = CircuitGraph()
    rel_delta, osc_flag, unc, budget, slow_stall = g.inputs(
        "rel_delta", "osc_flag", "unc", "budget", "slow_stall"
    )

    # Converged if rel_delta < 0.08 and uncertainty < 0.35
    is_small_move = 1.0 - g.step_ge(rel_delta, 0.08, eps=1e-3)
    is_confident = 1.0 - g.step_ge(unc, 0.35, eps=1e-3)
    not_osc = 1.0 - g.step_ge(osc_flag, 0.5, eps=1e-3)
    # Exact AND of 3 binary indicators via nested clamp: step_ge(a + b + c, 2.5)
    g_early_exit = g.step_ge(is_small_move + is_confident + not_osc, 2.5, eps=1e-2)

    # Needs more thinking if (rel_delta >= 0.20 OR uncertainty >= 0.55)
    is_moving = g.step_ge(rel_delta, 0.20, eps=1e-3)
    is_unc = g.step_ge(unc, 0.55, eps=1e-3)
    needs_more = g.step_ge(is_moving + is_unc, 0.5, eps=1e-2)

    has_budget = 1.0 - g.step_ge(budget, 0.85, eps=1e-3)
    not_stalled = 1.0 - g.step_ge(slow_stall, 0.5, eps=1e-3)
    # Request extra loop pass if needs_more AND has_budget AND not_stalled AND not_osc
    g_extra_loop = g.step_ge(needs_more + has_budget + not_stalled + not_osc, 3.5, eps=1e-2)

    # Epistemic hedge/refuse gate if oscillating OR (needs_more AND budget exhausted/stalled)
    out_of_time = g.step_ge((1.0 - has_budget) + (1.0 - not_stalled), 0.5, eps=1e-2)
    stuck_late = g.step_ge(needs_more + out_of_time, 1.5, eps=1e-2)
    g_uncertain_hedge = g.step_ge(g.step_ge(osc_flag, 0.5, eps=1e-3) + stuck_late, 0.5, eps=1e-2)

    return g.compile([g_early_exit, g_extra_loop, g_uncertain_hedge])


class MetacogLoopController(nn.Module):
    """Pass-Agreement Metacognition & Dynamic Loop Controller for Inkling-2-Mini.

    Calibrated with Inkling-2-Mini's empirically measured 3x-loop acceleration law:
      - Easy prompts decelerate from Pass 1 -> Pass 2 (`d_ratio = d_p2 / d_p1 < 0.85`)
      - Hard prompts accelerate from Pass 1 -> Pass 2 (`d_ratio = d_p2 / d_p1 > 1.10`)
    """

    def __init__(self):
        super().__init__()
        self.controller = build_loop_controller_dsl()
        self._history: List[torch.Tensor] = []
        self._deltas: List[float] = []
        self.last_report: Optional[Dict[str, Any]] = None

    def reset_token(self) -> None:
        self._history.clear()
        self._deltas.clear()
        self.last_report = None

    @torch.no_grad()
    def observe_pass(
        self,
        h_vec: torch.Tensor,
        uncertainty: float = 0.2,
        budget_frac: float = 0.5,
        slow_stall: float = 0.0,
    ) -> Dict[str, Any]:
        """Record one inner-loop pass state `h_vec [D]` and compute exact pass agreement,
        Inkling-2 acceleration ratio (`d_ratio`), and dynamic loop decision.
        """
        h = h_vec.detach().float().reshape(-1)
        self._history.append(h)
        p = len(self._history) - 1

        if p == 0:
            self._deltas.append(1.0)
            rep = {
                "pass": 0, "step_cos": 1.0, "rel_delta": 1.0, "d_ratio": 1.0, "osc_flag": 0.0,
                "regime": "INIT", "action": "CONTINUE",
                "g_early_exit": 0.0, "g_extra_loop": 0.0, "g_uncertain_hedge": 0.0,
            }
            self.last_report = rep
            return rep

        h_prev = self._history[-2]
        step_cos = float(F.cosine_similarity(h[None], h_prev[None]).item())
        rel_delta = float((h - h_prev).norm().item() / (h_prev.norm().item() + 1e-8))
        prev_delta = self._deltas[-1]
        self._deltas.append(rel_delta)
        d_ratio = rel_delta / max(1e-6, prev_delta) if p >= 2 else 1.0

        # Inkling-2-Mini real empirical pass-acceleration regime (Stage 3D A100 calibration!)
        if p >= 2 and d_ratio < 0.85:
            regime = "DECELERATING_EASY"
        elif p >= 2 and d_ratio > 1.10:
            regime = "ACCELERATING_HARD"
        else:
            regime = "STEADY"

        # Oscillation check: is h^(p) jumping BACK closer to h^(p-2) than to h^(p-1)?
        osc_flag = 0.0
        if p >= 2:
            h_prev2 = self._history[-3]
            cos_back = float(F.cosine_similarity(h[None], h_prev2[None]).item())
            if cos_back > step_cos + 0.05 and rel_delta > 0.12:
                osc_flag = 1.0

        dev = next(self.controller.parameters()).device
        eff_unc = min(1.0, float(uncertainty) + (0.20 if regime == "ACCELERATING_HARD" else 0.0))
        inp = torch.tensor(
            [[rel_delta, osc_flag, eff_unc, float(budget_frac), float(slow_stall)]],
            dtype=torch.float64,
            device=dev,
        )
        out = self.controller(inp)[0]
        g_exit = float(out[0].item())
        g_extra = float(out[1].item())
        g_hedge = float(out[2].item())

        if g_hedge >= 0.5:
            action = "HEDGE_OR_VERIFY"
        elif g_exit >= 0.5 or (p >= 2 and regime == "DECELERATING_EASY" and uncertainty < 0.30 and osc_flag == 0.0):
            action = "EARLY_EXIT"
        elif g_extra >= 0.5 or (p >= 2 and regime == "ACCELERATING_HARD" and budget_frac < 0.85 and slow_stall < 0.5 and osc_flag == 0.0):
            action = "EXTRA_LOOP"
        else:
            action = "CONTINUE"

        rep = {
            "pass": p,
            "step_cos": round(step_cos, 5),
            "rel_delta": round(rel_delta, 5),
            "d_ratio": round(d_ratio, 4),
            "regime": regime,
            "osc_flag": osc_flag,
            "action": action,
            "g_early_exit": round(g_exit, 3),
            "g_extra_loop": round(g_extra, 3),
            "g_uncertain_hedge": round(g_hedge, 3),
        }
        self.last_report = rep
        return rep


def verify() -> bool:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n=== Pass-Agreement Metacognition & Dynamic Loop Controller Verification ({device}) ===")
    mc = MetacogLoopController().to(device)
    st = mc.controller.stats()
    torch.manual_seed(42)

    # Case 1: Easy token -> Pass 0->1 converges tightly (rel_delta ~0.02, unc=0.10) -> EARLY_EXIT!
    mc.reset_token()
    h0 = torch.randn(256, device=device)
    h1 = h0 + 0.02 * torch.randn(256, device=device)
    _ = mc.observe_pass(h0, uncertainty=0.10, budget_frac=0.33)
    r_easy = mc.observe_pass(h1, uncertainty=0.10, budget_frac=0.67)

    # Case 2: Hard token -> Pass 0->1->2 still moving significantly (rel_delta ~0.45, unc=0.65), budget open -> EXTRA_LOOP!
    mc.reset_token()
    a0 = torch.randn(256, device=device)
    a1 = a0 + 0.5 * torch.randn(256, device=device)
    a2 = a1 + 0.5 * torch.randn(256, device=device)
    _ = mc.observe_pass(a0, uncertainty=0.70, budget_frac=0.33)
    _ = mc.observe_pass(a1, uncertainty=0.65, budget_frac=0.55)
    r_hard = mc.observe_pass(a2, uncertainty=0.65, budget_frac=0.70, slow_stall=0.0)

    # Case 3: Ping-pong oscillation (h0 -> h1 -> back near h0) -> HEDGE_OR_VERIFY!
    mc.reset_token()
    b0 = torch.randn(256, device=device)
    b1 = -b0 + 0.1 * torch.randn(256, device=device)
    b2 = b0 + 0.05 * torch.randn(256, device=device)
    _ = mc.observe_pass(b0, uncertainty=0.50, budget_frac=0.33)
    _ = mc.observe_pass(b1, uncertainty=0.50, budget_frac=0.67)
    r_osc = mc.observe_pass(b2, uncertainty=0.50, budget_frac=0.75)

    # Case 4: Hard token BUT Dual-Clock says slow_stall=1 -> stops extra loop & raises HEDGE_OR_VERIFY!
    mc.reset_token()
    _ = mc.observe_pass(a0, uncertainty=0.70, budget_frac=0.33)
    r_stall = mc.observe_pass(a1, uncertainty=0.70, budget_frac=0.67, slow_stall=1.0)

    ok = (
        r_easy["action"] == "EARLY_EXIT"
        and r_hard["action"] == "EXTRA_LOOP"
        and r_osc["action"] == "HEDGE_OR_VERIFY" and r_osc["osc_flag"] == 1.0
        and r_stall["action"] == "HEDGE_OR_VERIFY"
    )
    print(f"  DSL Controller: {st['nonzero_params']} nnz weights ({st['sparsity_pct']}% sparse)")
    print(f"  [1] Easy converged token  -> {r_easy['action']} (rel_delta={r_easy['rel_delta']})")
    print(f"  [2] Hard diverging token  -> {r_hard['action']} (rel_delta={r_hard['rel_delta']})")
    print(f"  [3] Pass 0<->2 oscillation -> {r_osc['action']} (osc_flag={r_osc['osc_flag']})")
    print(f"  [4] Hard + Slow-Stall     -> {r_stall['action']} -> {'PASS' if ok else 'FAIL'}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.parse_args()
    sys.exit(0 if verify() else 1)


if __name__ == "__main__":
    main()
