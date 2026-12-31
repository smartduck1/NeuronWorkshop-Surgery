"""Track proposed operations with a reversible clock and compare them to a terminal condition."""

from __future__ import annotations

import dataclasses


import math


from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set

import torch

import torch.nn as nn

from .wsp_compiler import CircuitGraph, CompiledCircuit

from .wsp_fastweights import InLoopFastWeightBlock

from .wsp_pulse_clock import OrthogonalOscillatorBank


class ReversiblePulseClock(OrthogonalOscillatorBank):
    """Extends `OrthogonalOscillatorBank` with exact time-reversal `rewind_ticks(n)` using `R^T`!
    Because `R^T R = I`, rewinding `n` steps from a future goal state recovers the exact prior
    phase vector to machine precision (`< 1e-12`).
    """

    @torch.no_grad()
    def rewind_ticks(self, n_ticks: int = 1) -> torch.Tensor:
        """Step the internal clock BACKWARD by `n_ticks` via exact orthogonal transpose `R^T`."""
        s = self.state.unsqueeze(0)
        Rt = self.tick_linear.weight.T
        for _ in range(n_ticks):
            s = torch.matmul(s, Rt.T)
        self.state.copy_(s[0])
        self.tick_count -= n_ticks
        self.elapsed_sec -= n_ticks * self.dt_unit
        return self.state

    @torch.no_grad()
    def rewind_dt(self, dt_sec: float) -> torch.Tensor:
        """Step backward by arbitrary continuous `dt_sec` (exact negative angle rotation)."""
        if dt_sec <= 0.0:
            return self.state
        thetas = -self.omegas * float(dt_sec)
        cos_t, sin_t = (torch.cos(thetas), torch.sin(thetas))
        c_old, s_old = (self.state[0::2], self.state[1::2])
        self.state[0::2] = cos_t * c_old - sin_t * s_old
        self.state[1::2] = sin_t * c_old + cos_t * s_old
        self.elapsed_sec -= float(dt_sec)
        self.tick_count -= 1
        return self.state


def build_goal_verifier_dsl(tau_tokens: float = 8.0, prune_eps: float = 0.15) -> CompiledCircuit:
    """Compile the strict Goal-Verification & Time-Token Decay logic into exact ReLU weights!

    Inputs [6]:
      0: `hypothetical`     (1.0 if goal was backward-seeded as an imagined future target)
      1: `forward_verified` (1.0 ONLY if strict forward replay succeeded at EVERY step!)
      2: `goal_match`       (1.0 iff forward-replayed final state actually satisfies Goal G!)
      3: `magic_step`       (1.0 if ANY transition had missing preconditions / impossible jump!)
      4: `token_energy`     (current time-token weight in [0, 1])
      5: `dt_steps`         (elapsed steps since last decay update)

    Outputs [4]:
      0: `g_achieved`       (1.0 STRICTLY iff forward_verified==1 AND goal_match==1 AND magic_step==0!
                             NOTE: `hypothetical` has ZERO positive path into `g_achieved` ->
                             mathematically immune to False Completion Bias!)
      1: `g_magic_reject`   (1.0 iff magic_step == 1!)
      2: `g_unverified_hyp` (1.0 iff hypothetical == 1 AND forward_verified == 0 -> warns model:
                             "This is ONLY an imagined goal, NOT completed yet!")
      3: `next_energy`      (decayed time-token energy `token_energy * exp(-dt/tau)`, zeroed cleanly
                             below `prune_eps` so old time-tokens NEVER build up!)
    """
    g = CircuitGraph()
    hyp, fwd_ok, g_match, magic, energy, dt = g.inputs(
        "hyp", "fwd_ok", "g_match", "magic", "energy", "dt"
    )
    b_hyp = g.step_ge(hyp, 0.5, eps=0.001)
    b_fwd = g.step_ge(fwd_ok, 0.5, eps=0.001)
    b_match = g.step_ge(g_match, 0.5, eps=0.001)
    b_magic = g.step_ge(magic, 0.5, eps=0.001)
    no_magic = 1.0 - b_magic
    g_achieved = g.step_ge(b_fwd + b_match + no_magic, 2.5, eps=0.01)
    g_magic_reject = b_magic
    g_unverified_hyp = g.step_ge(b_hyp + (1.0 - g_achieved), 1.5, eps=0.01)
    knots_x = [4.0 * tau_tokens * k / 24.0 for k in range(25)]
    knots_y = [math.exp(-x / tau_tokens) for x in knots_x]
    dt_c = g.min(g.max(dt, g.const(0.0)), g.const(4.0 * tau_tokens))
    decay_fac = g.pwl_table(dt_c, knots_x, knots_y)
    decayed = g.mul(energy, decay_fac)
    above_prune = g.step_ge(decayed, prune_eps, eps=0.001)
    keep_gate = g.step_ge(above_prune + (1.0 - g_achieved), 1.5, eps=0.01)
    next_energy = g.mul(decayed, keep_gate)
    return g.compile([g_achieved, g_magic_reject, g_unverified_hyp, next_energy])


@dataclasses.dataclass(frozen=True)
class ActionOp:
    """Explicit causal operator with exact preconditions, add-effects, and delete-effects."""

    name: str
    preconds: FrozenSet[str]
    add_effects: FrozenSet[str]
    del_effects: FrozenSet[str] = frozenset()


class BackwardGoalEngine(nn.Module):
    """Internal Goal Scratchpad + Reversible Backward Clock + Anti-Hallucination Planner."""

    def __init__(self, hidden_size: int = 2304, tau_tokens: float = 8.0, prune_eps: float = 0.15):
        super().__init__()
        self.rev_clock = ReversiblePulseClock(dt_unit=1.0)
        self.verifier_dsl = build_goal_verifier_dsl(tau_tokens=tau_tokens, prune_eps=prune_eps)
        self.goal_pad = InLoopFastWeightBlock(hidden_size=hidden_size, n_neurons=32, d_val=16)
        self.tau_tokens = float(tau_tokens)
        self.prune_eps = float(prune_eps)
        self._active_goals: Dict[str, Set[str]] = {}

    def reset_goals(self) -> None:
        self.rev_clock.reset()
        self.goal_pad.reset_fast_weights()
        self._active_goals.clear()

    @torch.no_grad()
    def set_goal(
        self,
        name: str,
        target_predicates: Sequence[str],
        priority: float = 1.0,
        future_steps: int = 4,
    ) -> Dict[str, Any]:
        """Register a goal into the internal weight scratchpad (`W_goal`).
        CRITICAL: Sets `hypothetical=1.0`, `forward_verified=0.0`, `goal_match=0.0` so
        the model CANNOT experience false completion bias just from imagining the goal!
        """
        nm = name.strip().lower()
        k = self.goal_pad._key_for_var(nm)
        self.rev_clock.pulse_ticks(future_steps)
        future_phase = self.rev_clock.state[:8].clone()
        self.rev_clock.rewind_ticks(future_steps)
        v = torch.zeros(16, dtype=torch.float64, device=self.goal_pad.W_fast.device)
        v[0] = float(priority)
        v[1] = 1.0
        v[2] = 0.0
        v[3] = 0.0
        v[4] = 0.0
        v[5] = float(future_steps)
        v[6] = 1.0
        v[7:15] = future_phase.to(device=v.device, dtype=torch.float64)
        self.goal_pad.delta_rule_write(k, v, write_gate=1.0, decay=1.0)
        self._active_goals[nm] = set(target_predicates)
        return self.inspect_goal(nm)

    @torch.no_grad()
    def inspect_goal(self, name: str, dt_steps: float = 0.0) -> Dict[str, Any]:
        """Run the compiled DSL verifier weights on goal slot `name`."""
        nm = name.strip().lower()
        k = self.goal_pad._key_for_var(nm)
        v = self.goal_pad.fast_read(k)
        dev = next(self.verifier_dsl.parameters()).device
        inp = torch.tensor(
            [
                [
                    float(v[1].item()),
                    float(v[2].item()),
                    float(v[4].item()),
                    float(v[3].item()),
                    float(v[6].item()),
                    float(dt_steps),
                ]
            ],
            dtype=torch.float64,
            device=dev,
        )
        out = self.verifier_dsl(inp)[0]
        return {
            "goal": nm,
            "g_achieved": round(float(out[0].item()), 4),
            "g_magic_reject": round(float(out[1].item()), 4),
            "g_unverified_hyp": round(float(out[2].item()), 4),
            "time_token_energy": round(float(out[3].item()), 4),
            "hypothetical": bool(v[1].item() > 0.5),
            "forward_verified": bool(v[2].item() > 0.5),
            "magic_step": bool(v[3].item() > 0.5),
        }

    @torch.no_grad()
    def decay_and_prune_time_tokens(self, dt_steps: float = 1.0) -> Dict[str, Any]:
        """Decay ALL goal/time-token energies in the internal scratchpad via the compiled
        `exp(-dt/tau)` spline and evict any slot whose energy drops below `prune_eps` (or
        is already verified complete) to exact `0.0` so time-tokens NEVER build up!
        """
        evicted: List[str] = []
        active_after: Dict[str, float] = {}
        for nm in list(self._active_goals.keys()):
            st = self.inspect_goal(nm, dt_steps=dt_steps)
            k = self.goal_pad._key_for_var(nm)
            v = self.goal_pad.fast_read(k).clone()
            new_e = st["time_token_energy"]
            if new_e <= 1e-06:
                self.goal_pad.delta_rule_write(k, torch.zeros_like(v), write_gate=1.0, decay=1.0)
                self._active_goals.pop(nm, None)
                evicted.append(nm)
            else:
                v[6] = new_e
                v[0] = v[0] * (new_e / max(1e-09, float(v[6].item()))) if v[6].item() > 0 else v[0]
                self.goal_pad.delta_rule_write(k, v, write_gate=1.0, decay=1.0)
                active_after[nm] = new_e
        return {
            "evicted": evicted,
            "remaining_energies": active_after,
            "active_count": len(active_after),
        }

    @torch.no_grad()
    def backward_bootstrap_plan(
        self,
        goal_name: str,
        initial_state: Sequence[str],
        operators: Sequence[ActionOp],
        max_depth: int = 8,
    ) -> Dict[str, Any]:
        """Pass 0: Goal-Conditioned Backward Regression using the Reversible Clock (`R^T`).

        Rewinds backward from Goal `G` to find a minimal action chain whose preconditions
        are satisfied by `initial_state`, WITHOUT ever marking the goal as achieved until
        `verify_plan_forward()` independently replays and confirms every single step!
        """
        nm = goal_name.strip().lower()
        target = frozenset(self._active_goals[nm])
        init_set = frozenset(initial_state)
        from collections import deque

        q = deque([(target, [])])
        visited = {target}
        found_plan: Optional[List[ActionOp]] = None
        while q:
            needed, rev_ops = q.popleft()
            if needed.issubset(init_set):
                found_plan = list(reversed(rev_ops))
                break
            if len(rev_ops) >= max_depth:
                continue
            self.rev_clock.rewind_ticks(1)
            for op in operators:
                if not needed & op.add_effects:
                    continue
                if needed & op.del_effects:
                    continue
                prev_needed = needed - op.add_effects | op.preconds
                if prev_needed not in visited:
                    visited.add(prev_needed)
                    q.append((prev_needed, rev_ops + [op]))
        if found_plan is None:
            return {"found": False, "plan": [], "status": self.inspect_goal(nm)}
        k = self.goal_pad._key_for_var(nm)
        v = self.goal_pad.fast_read(k).clone()
        v[5] = float(len(found_plan))
        self.goal_pad.delta_rule_write(k, v, write_gate=1.0, decay=1.0)
        return {
            "found": True,
            "plan": [op.name for op in found_plan],
            "ops": found_plan,
            "status_before_forward_check": self.inspect_goal(nm),
        }

    @torch.no_grad()
    def verify_plan_forward(
        self, goal_name: str, initial_state: Sequence[str], candidate_ops: Sequence[ActionOp]
    ) -> Dict[str, Any]:
        """Pass 1 & 2: Strict Forward Causal Replay + Anti-Magic-Step + Anti-False-Completion Check!

        Replays `candidate_ops` strictly forward from `initial_state`:
          - Checks EVERY precondition `op.preconds <= cur_state` before applying effects.
          - If ANY precondition is missing -> flags `magic_step = 1.0` (MAGIC-STEP HALLUCINATION CAUGHT!).
          - Only flips `forward_verified = 1.0` and `goal_match = 1.0` inside `W_goal` if ALL
            steps are causally valid AND the final state actually contains all goal predicates!
        """
        nm = goal_name.strip().lower()
        target = self._active_goals[nm]
        cur = set(initial_state)
        magic_step = False
        failed_step: Optional[Dict[str, Any]] = None
        for step_idx, op in enumerate(candidate_ops):
            missing = sorted(op.preconds - cur)
            if missing:
                magic_step = True
                failed_step = {"step": step_idx, "action": op.name, "missing_preconds": missing}
                break
            cur.difference_update(op.del_effects)
            cur.update(op.add_effects)
            self.rev_clock.pulse_ticks(1)
        goal_match = not magic_step and target.issubset(cur)
        fwd_ok = not magic_step and goal_match
        k = self.goal_pad._key_for_var(nm)
        v = self.goal_pad.fast_read(k).clone()
        v[2] = 1.0 if fwd_ok else 0.0
        v[3] = 1.0 if magic_step else 0.0
        v[4] = 1.0 if goal_match else 0.0
        self.goal_pad.delta_rule_write(k, v, write_gate=1.0, decay=1.0)
        verdict = self.inspect_goal(nm)
        return {
            "achieved": verdict["g_achieved"] > 0.5,
            "magic_step_rejected": verdict["g_magic_reject"] > 0.5,
            "unverified_hypothesis": verdict["g_unverified_hyp"] > 0.5,
            "failed_step": failed_step,
            "final_state": sorted(cur),
            "verdict": verdict,
        }
