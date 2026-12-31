"""Estimate when to revise a partial response, revisit a step or finish."""

from __future__ import annotations


from typing import Any, Dict, List, Optional

import torch
import math

import torch.nn as nn

import torch.nn.functional as F

from .wsp_compiler import CircuitGraph, CompiledCircuit


def build_loop_controller_dsl() -> CompiledCircuit:
    """Build a small controller for relative hidden-state movement.

    Inputs [5]:
      0: `rel_delta`    (||h^(p) - h^(p-1)|| / ||h^(p-1)||, >= 0)
      1: `osc_flag`     (1.0 if h^(p) is bouncing back toward h^(p-2), else 0.0)
      2: `uncertainty`  (normalized epistemic uncertainty in [0, 1])
      3: `budget_frac`  (inner-loop / thinking budget consumed in [0, 1])
      4: `slow_stall`   (1.0 if Dual-Clock thought speed is bottlenecked/stalled, else 0.0)

    Outputs [3]:
      0: `g_early_exit`     (low movement and low supplied uncertainty suggest testing an early exit)
      1: `g_extra_loop`     (diverging/uncertain & budget open & not stalled -> request extra pass!)
      2: `g_uncertain_hedge` (oscillating or still diverging near budget limit -> hedge/verify!)
    """
    g = CircuitGraph()
    rel_delta, osc_flag, unc, budget, slow_stall = g.inputs(
        "rel_delta", "osc_flag", "unc", "budget", "slow_stall"
    )
    is_small_move = 1.0 - g.step_ge(rel_delta, 0.08, eps=0.001)
    is_confident = 1.0 - g.step_ge(unc, 0.35, eps=0.001)
    not_osc = 1.0 - g.step_ge(osc_flag, 0.5, eps=0.001)
    g_early_exit = g.step_ge(is_small_move + is_confident + not_osc, 2.5, eps=0.01)
    is_moving = g.step_ge(rel_delta, 0.2, eps=0.001)
    is_unc = g.step_ge(unc, 0.55, eps=0.001)
    needs_more = g.step_ge(is_moving + is_unc, 0.5, eps=0.01)
    has_budget = 1.0 - g.step_ge(budget, 0.85, eps=0.001)
    not_stalled = 1.0 - g.step_ge(slow_stall, 0.5, eps=0.001)
    g_extra_loop = g.step_ge(needs_more + has_budget + not_stalled + not_osc, 3.5, eps=0.01)
    out_of_time = g.step_ge(1.0 - has_budget + (1.0 - not_stalled), 0.5, eps=0.01)
    stuck_late = g.step_ge(needs_more + out_of_time, 1.5, eps=0.01)
    g_uncertain_hedge = g.step_ge(g.step_ge(osc_flag, 0.5, eps=0.001) + stuck_late, 0.5, eps=0.01)
    return g.compile([g_early_exit, g_extra_loop, g_uncertain_hedge])


class MetacogLoopController(nn.Module):
    """Monitor successive passes of any fixed-size hidden state.

    The thresholds are heuristics. A state change alone cannot establish whether
    the answer improved. Reports supply suggestions and never stop a model.
    """

    def __init__(self, *, slow_ratio=0.85,fast_ratio=1.10,oscillation_margin=0.05,
                 oscillation_delta=0.12,controller=None):
        super().__init__()
        if (any(type(v) not in (int,float) or not math.isfinite(v)for v in
                (slow_ratio,fast_ratio,oscillation_margin,oscillation_delta)) or
            not 0<slow_ratio<=1<=fast_ratio or slow_ratio==fast_ratio or
            not 0<=oscillation_margin<=2 or oscillation_delta<0):
            raise ValueError("Invalid loop-motion thresholds")
        self.slow_ratio=slow_ratio
        self.fast_ratio=fast_ratio
        self.oscillation_margin=oscillation_margin
        self.oscillation_delta=oscillation_delta
        self.controller = build_loop_controller_dsl() if controller is None else controller
        self._history: List[torch.Tensor] = []
        self._deltas: List[float] = []
        self.last_report: Optional[Dict[str, Any]] = None
        self._passes=0
        self._shape=None

    def reset_token(self) -> None:
        self._history.clear()
        self._deltas.clear()
        self.last_report = None
        self._passes=0
        self._shape=None

    @torch.no_grad()
    def observe_pass(
        self,
        h_vec: torch.Tensor,
        uncertainty: float = 0.2,
        budget_frac: float = 0.5,
        slow_stall: float = 0.0,
    ) -> Dict[str, Any]:
        """Measure relative motion, pass agreement and a suggested next action."""
        if any(type(v)not in(int,float)or not 0<=v<=1 for v in (uncertainty,budget_frac,slow_stall)):
            raise ValueError("Use unit-interval controller inputs")
        if (not torch.is_tensor(h_vec) or not h_vec.is_floating_point() or not h_vec.numel() or
                h_vec.is_meta or not torch.isfinite(h_vec).all()):
            raise ValueError("Supply one nonempty finite floating-point state")
        if self._history and (h_vec.shape!=self._shape or h_vec.device!=self._history[-1].device):
            raise ValueError("State layout changed. Reset the token first.")
        dtype=torch.float64 if h_vec.device.type in ("cpu","cuda") else torch.float32
        h=h_vec.detach().to(dtype=dtype).reshape(-1).clone()
        if not torch.isfinite(h.norm()):
            raise ValueError("State norm overflow")
        p=self._passes
        if p == 0:
            self._shape=h_vec.shape
            self._history=[h]
            self._passes=1
            self._deltas=[1.0]
            rep = {
                "pass": 0,
                "step_cos": 1.0,
                "rel_delta": 1.0,
                "d_ratio": 1.0,
                "osc_flag": 0.0,
                "regime": "INIT",
                "action": "CONTINUE",
                "g_early_exit": 0.0,
                "g_extra_loop": 0.0,
                "g_uncertain_hedge": 0.0,
            }
            self.last_report = rep
            return rep
        h_prev = self._history[-1]
        step_cos = float(F.cosine_similarity(h[None], h_prev[None]).item())
        rel_delta = float((h - h_prev).norm().item() / (h_prev.norm().item() + 1e-08))
        prev_delta = self._deltas[-1]
        d_ratio = rel_delta / max(1e-06, prev_delta) if p >= 2 else 1.0
        if not all(math.isfinite(x)for x in (step_cos,rel_delta,d_ratio)):
            raise ValueError("Invalid pass movement")
        if p >= 2 and d_ratio < self.slow_ratio:
            regime = "DECELERATING_EASY"
        elif p >= 2 and d_ratio > self.fast_ratio:
            regime = "ACCELERATING_HARD"
        else:
            regime = "STEADY"
        osc_flag = 0.0
        if p >= 2:
            h_prev2 = self._history[-2]
            cos_back = float(F.cosine_similarity(h[None], h_prev2[None]).item())
            if cos_back > step_cos + self.oscillation_margin and rel_delta > self.oscillation_delta:
                osc_flag = 1.0
        param=next(self.controller.parameters(),None)
        if param is None:param=next(self.controller.buffers(),None)
        dev = param.device if param is not None else h.device
        dtype = param.dtype if param is not None and param.is_floating_point() else torch.float64
        eff_unc = min(1.0, float(uncertainty) + (0.2 if regime == "ACCELERATING_HARD" else 0.0))
        inp = torch.tensor(
            [[rel_delta, osc_flag, eff_unc, float(budget_frac), float(slow_stall)]],
            dtype=dtype,
            device=dev,
        )
        out = self.controller(inp)
        if not torch.is_tensor(out) or tuple(out.shape)!=(1,3) or not torch.isfinite(out).all():
            raise ValueError("A controller must emit three finite scores")
        out=out[0]
        g_exit = float(out[0].item())
        g_extra = float(out[1].item())
        g_hedge = float(out[2].item())
        if g_hedge >= 0.5:
            action = "HEDGE_OR_VERIFY"
        elif g_exit >= 0.5 or (
            p >= 2 and regime == "DECELERATING_EASY" and (uncertainty < 0.3) and (osc_flag == 0.0)
        ):
            action = "EARLY_EXIT"
        elif g_extra >= 0.5 or (
            p >= 2
            and regime == "ACCELERATING_HARD"
            and (budget_frac < 0.85)
            and (slow_stall < 0.5)
            and (osc_flag == 0.0)
        ):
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
        self._history=[h_prev,h]
        self._deltas=[rel_delta]
        self._passes=p+1
        self.last_report = rep
        return rep
