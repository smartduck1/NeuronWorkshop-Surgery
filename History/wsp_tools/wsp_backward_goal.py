"""Backward Clock, Goal-Conditioned Backward Planning & Internal Goal Scratchpad (wsp_backward_goal.py).

Implements **Future-State Bootstrapping (Goal-Conditioned Backward Planning)** in weight space
for Inkling-2-Mini's 3x inner loop — with strict mathematical defenses against **False Completion
Bias**, **Magic-Step Hallucination**, and **Time-Token Buildup**:

  1. Exact Reversible Orthogonal Clock (`ReversiblePulseClock`):
     - Forward tick  : `s_{t+1} = R @ s_t`
     - Backward tick : `s_{t-1} = R^T @ s_t` (exact inverse because `R^T R = I`!)
     - Rewinding `N` steps from a future goal timestamp `T_goal` back to `t = 0` recovers
       the original phase vector to `< 1e-12` precision!
  2. Time-Token Decay & Auto-Eviction (`GoalScratchpadBlock`, backed by `InLoopFastWeightBlock`):
     - Dedicated internal weight scratchpad (`W_goal [16 x 32]`) holding up to 32 active
       goals/subgoals with strictly separated channels:
         * slot 0 : `priority` (decays exponentially with compiled `exp(-dt / tau)`!)
         * slot 1 : `hypothetical_flag` (1.0 when seeded by backward planning — NEVER implies done!)
         * slot 2 : `forward_verified_flag` (0.0 by default; ONLY the forward verifier can flip to 1.0!)
         * slot 3 : `magic_step_flag` (1.0 if ANY step failed causal precondition check!)
         * slot 4 : `goal_match_flag` (1.0 iff forward-replayed final state satisfies ALL goal predicates!)
         * slot 5 : `step_depth` (distance from goal in backward chain)
         * slot 6 : `time_token_energy` (decays every step; evicted to exact 0.0 when `< prune_eps`
                                         so stale goals & time-tokens NEVER build up!)
         * slots 7..14: stamped backward-clock phase coordinates
  3. DSL-Compiled Anti-False-Completion & Anti-Magic-Step Gate (`build_goal_verifier_dsl`):
     - Zero-cancellation nested-ReLU gate bank compiled via `wsp_compiler.CircuitGraph`:
         * `g_achieved`   == 1.0 ONLY IF `forward_verified == 1` AND `goal_match == 1` AND `magic_step == 0`!
                           (A hypothetical backward-seeded goal with `hypothetical=1, forward_verified=0`
                            ALWAYS outputs `g_achieved = 0.0` -> ZERO False Completion Bias!)
         * `g_magic_alarm` == 1.0 if `magic_step == 1` OR (`hypothetical == 1` AND `forward_verified == 0`)
         * `g_keep_slot`   == 1.0 iff `time_token_energy >= prune_eps` AND NOT achieved (auto-prunes!)
  4. Bidirectional Goal Planner & Strict Forward Causal Verifier (`BackwardGoalEngine`):
     - **Pass 0 (Backward Bootstrapping):** Starting from target goal `G`, rewinds the clock
       (`R^T`) and chains backwards through operators whose effects produce missing goal
       predicates, recording candidate subgoals into the Goal Scratchpad as `HYPOTHETICAL`.
     - **Pass 1 (Strict Forward Causal Replay):** Replays the candidate action sequence
       STRICTLY FORWARD from the real initial state `S_0`, verifying `preconds(a_i) <= S_i`
       at EVERY step! Any skipped precondition or impossible leap immediately trips
       `magic_step_flag = 1.0` and rejects the plan!
     - **Pass 2 (Goal-Achievement Verification & Time-Token Decay):** Runs the compiled DSL
       verifier to set `g_achieved` ONLY on genuinely verified plans, decays all time-tokens,
       and evicts stale/completed slots to exact `0.0`!

Usage:
    python wsp_tools/wsp_backward_goal.py --verify
"""
from __future__ import annotations

import argparse
import dataclasses
import gc
import math
import os
import sys
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from wsp_tools.wsp_compiler import CircuitGraph, CompiledCircuit
from wsp_tools.wsp_fastweights import InLoopFastWeightBlock
from wsp_tools.wsp_pulse_clock import OrthogonalOscillatorBank
from wsp_tools.wsp_spectral import export_diff_to_lora, spectral_capacity_audit
from wsp_tools.wsp_surgery import WeightPatchTransaction, alpha_edit_linear

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)


# ---------------------------------------------------------------------------
# 1. Exact Reversible Orthogonal Clock (Forward R, Backward R^T!)
# ---------------------------------------------------------------------------

class ReversiblePulseClock(OrthogonalOscillatorBank):
    """Extends `OrthogonalOscillatorBank` with exact time-reversal `rewind_ticks(n)` using `R^T`!
    Because `R^T R = I`, rewinding `n` steps from a future goal state recovers the exact prior
    phase vector to machine precision (`< 1e-12`).
    """

    @torch.no_grad()
    def rewind_ticks(self, n_ticks: int = 1) -> torch.Tensor:
        """Step the internal clock BACKWARD by `n_ticks` via exact orthogonal transpose `R^T`."""
        s = self.state.unsqueeze(0)
        Rt = self.tick_linear.weight.T  # exact inverse of R!
        for _ in range(n_ticks):
            s = torch.matmul(s, Rt.T)  # linear(s) = s @ R^T -> inverse is s @ R = s @ (R^T)^T!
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
        cos_t, sin_t = torch.cos(thetas), torch.sin(thetas)
        c_old, s_old = self.state[0::2], self.state[1::2]
        self.state[0::2] = cos_t * c_old - sin_t * s_old
        self.state[1::2] = sin_t * c_old + cos_t * s_old
        self.elapsed_sec -= float(dt_sec)
        self.tick_count -= 1
        return self.state


# ---------------------------------------------------------------------------
# 2. DSL-Compiled Anti-False-Completion, Anti-Magic-Step & Decay Gate Bank
# ---------------------------------------------------------------------------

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

    b_hyp = g.step_ge(hyp, 0.5, eps=1e-3)
    b_fwd = g.step_ge(fwd_ok, 0.5, eps=1e-3)
    b_match = g.step_ge(g_match, 0.5, eps=1e-3)
    b_magic = g.step_ge(magic, 0.5, eps=1e-3)
    no_magic = 1.0 - b_magic

    # STRICT 3-way AND: achieved IFF forward_verified AND goal_match AND NOT magic_step!
    g_achieved = g.step_ge(b_fwd + b_match + no_magic, 2.5, eps=1e-2)
    g_magic_reject = b_magic
    # Unverified hypothesis warning: hypothetical=1 AND NOT achieved
    g_unverified_hyp = g.step_ge(b_hyp + (1.0 - g_achieved), 1.5, eps=1e-2)

    # Time-token decay factor via 25-knot exp(-dt / tau) spline + hard eviction below prune_eps
    knots_x = [4.0 * tau_tokens * k / 24.0 for k in range(25)]
    knots_y = [math.exp(-x / tau_tokens) for x in knots_x]
    dt_c = g.min(g.max(dt, g.const(0.0)), g.const(4.0 * tau_tokens))
    decay_fac = g.pwl_table(dt_c, knots_x, knots_y)
    decayed = g.mul(energy, decay_fac)
    # Zero out if below prune_eps OR if already achieved (cleanly evict finished goals!)
    above_prune = g.step_ge(decayed, prune_eps, eps=1e-3)
    keep_gate = g.step_ge(above_prune + (1.0 - g_achieved), 1.5, eps=1e-2)
    next_energy = g.mul(decayed, keep_gate)

    return g.compile([g_achieved, g_magic_reject, g_unverified_hyp, next_energy])


# ---------------------------------------------------------------------------
# 3. Domain Operator & Bidirectional Planner + Strict Forward Verifier
# ---------------------------------------------------------------------------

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
        self._active_goals: Dict[str, Set[str]] = {}  # goal_name -> required predicates

    def reset_goals(self) -> None:
        self.rev_clock.reset()
        self.goal_pad.reset_fast_weights()
        self._active_goals.clear()

    @torch.no_grad()
    def set_goal(self, name: str, target_predicates: Sequence[str], priority: float = 1.0, future_steps: int = 4) -> Dict[str, Any]:
        """Register a goal into the internal weight scratchpad (`W_goal`).
        CRITICAL: Sets `hypothetical=1.0`, `forward_verified=0.0`, `goal_match=0.0` so
        the model CANNOT experience false completion bias just from imagining the goal!
        """
        nm = name.strip().lower()
        k = self.goal_pad._key_for_var(nm)
        # Stamp with future clock phase (advance to T_goal, stamp, then rewind back!)
        self.rev_clock.pulse_ticks(future_steps)
        future_phase = self.rev_clock.state[:8].clone()
        self.rev_clock.rewind_ticks(future_steps)

        v = torch.zeros(16, dtype=torch.float64, device=self.goal_pad.W_fast.device)
        v[0] = float(priority)
        v[1] = 1.0   # hypothetical_flag = 1 (imagined target, NOT done!)
        v[2] = 0.0   # forward_verified_flag = 0 (strictly locked until forward replay passes!)
        v[3] = 0.0   # magic_step_flag = 0
        v[4] = 0.0   # goal_match_flag = 0
        v[5] = float(future_steps)
        v[6] = 1.0   # time_token_energy starts at 1.0 (decays every step!)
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
            [[float(v[1].item()), float(v[2].item()), float(v[4].item()), float(v[3].item()), float(v[6].item()), float(dt_steps)]],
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
            if new_e <= 1e-6:
                # Zero out the entire scratchpad slot cleanly!
                self.goal_pad.delta_rule_write(k, torch.zeros_like(v), write_gate=1.0, decay=1.0)
                self._active_goals.pop(nm, None)
                evicted.append(nm)
            else:
                v[6] = new_e
                v[0] = v[0] * (new_e / max(1e-9, float(v[6].item()))) if v[6].item() > 0 else v[0]
                self.goal_pad.delta_rule_write(k, v, write_gate=1.0, decay=1.0)
                active_after[nm] = new_e
        return {"evicted": evicted, "remaining_energies": active_after, "active_count": len(active_after)}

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

        # BFS backward regression over goal-sets (guaranteed shortest non-cyclic backward chain!)
        from collections import deque
        # State in backward search: (subgoals_needed, reversed_plan_ops)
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
            # Step backward clock for each regression depth!
            self.rev_clock.rewind_ticks(1)
            for op in operators:
                # Relevant iff op achieves at least one currently needed predicate
                # and does NOT delete another still-needed predicate!
                if not (needed & op.add_effects):
                    continue
                if needed & op.del_effects:
                    continue
                prev_needed = (needed - op.add_effects) | op.preconds
                if prev_needed not in visited:
                    visited.add(prev_needed)
                    q.append((prev_needed, rev_ops + [op]))

        if found_plan is None:
            return {"found": False, "plan": [], "status": self.inspect_goal(nm)}

        # Record backward depth into scratchpad — keeping `forward_verified = 0.0`!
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
        self,
        goal_name: str,
        initial_state: Sequence[str],
        candidate_ops: Sequence[ActionOp],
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

        goal_match = (not magic_step) and target.issubset(cur)
        fwd_ok = (not magic_step) and goal_match

        # Update ONLY the verified/magic/match bits in the internal Goal Scratchpad!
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


# ---------------------------------------------------------------------------
# 4. Full 6-Part Verification Suite (Local RTX 5000)
# ---------------------------------------------------------------------------

def verify_all(model_id: str = "./local-model") -> bool:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n=== Backward Clock, Goal Scratchpad & Anti-Hallucination Verification ({device}) ===")
    eng = BackwardGoalEngine(hidden_size=256, tau_tokens=6.0, prune_eps=0.15).to(device)

    # [Test 1] Exact Orthogonal Clock Reversibility (Forward 1,000 ticks -> Backward R^T 1,000 ticks!)
    eng.rev_clock.reset()
    s0 = eng.rev_clock.state.clone()
    eng.rev_clock.pulse_ticks(1000)
    eng.rev_clock.rewind_ticks(1000)
    rev_err = float((eng.rev_clock.state - s0).abs().max().item())
    ok_1 = rev_err < 1e-11 and abs(eng.rev_clock.elapsed_sec) < 1e-9
    print(f"  [Test 1] Reversible Clock R^T (+1000 -> -1000 ticks): max_err={rev_err:.2e}, t={eng.rev_clock.elapsed_sec:.1f} -> {'OK' if ok_1 else 'FAIL'}")

    # [Test 2] Anti-False-Completion Bias Trap!
    # Seed a goal ("deploy_release") into the scratchpad as HYPOTHETICAL -> must NOT report achieved!
    ops = [
        ActionOp("unlock_lab", preconds=frozenset({"has_key"}), add_effects=frozenset({"lab_open"})),
        ActionOp("fetch_battery", preconds=frozenset({"lab_open"}), add_effects=frozenset({"has_battery"})),
        ActionOp("install_battery", preconds=frozenset({"has_battery", "robot_off"}), add_effects=frozenset({"robot_powered"})),
        ActionOp("boot_robot", preconds=frozenset({"robot_powered"}), add_effects=frozenset({"robot_online"})),
    ]
    eng.reset_goals()
    st_seed = eng.set_goal("boot_mission", target_predicates=["robot_online"], future_steps=4)
    ok_2 = (st_seed["g_achieved"] == 0.0) and (st_seed["g_unverified_hyp"] == 1.0)
    print(f"  [Test 2] Anti-False-Completion Guard (seeded goal before proof): achieved={st_seed['g_achieved']}, unverified_hyp={st_seed['g_unverified_hyp']} -> {'OK' if ok_2 else 'FAIL'}")

    # [Test 3] Anti-Magic-Step Hallucination Trap!
    # Feed a hallucinated shortcut plan that skips `unlock_lab` & `fetch_battery` and tries to jump straight to `install_battery`!
    init_s = ["has_key", "robot_off"]
    hallucinated_plan = [ops[2], ops[3]]  # skips unlocking lab & fetching battery!
    res_magic = eng.verify_plan_forward("boot_mission", init_s, hallucinated_plan)
    ok_3 = (not res_magic["achieved"]) and res_magic["magic_step_rejected"] and "has_battery" in res_magic["failed_step"]["missing_preconds"]
    print(f"  [Test 3] Anti-Magic-Step Trap (skipped prereq): achieved={res_magic['achieved']}, magic_rejected={res_magic['magic_step_rejected']}, caught={res_magic['failed_step']} -> {'OK' if ok_3 else 'FAIL'}")

    # [Test 4] True Goal-Conditioned Backward Planning -> Strict Forward Causal Verification!
    eng.reset_goals()
    eng.set_goal("boot_mission", target_predicates=["robot_online"], future_steps=4)
    bp = eng.backward_bootstrap_plan("boot_mission", init_s, ops)
    # Before forward replay, goal STILL must be unverified!
    still_locked = bp["status_before_forward_check"]["g_achieved"] == 0.0
    res_fwd = eng.verify_plan_forward("boot_mission", init_s, bp["ops"])
    ok_4 = bp["found"] and still_locked and res_fwd["achieved"] and (not res_fwd["magic_step_rejected"]) and bp["plan"] == ["unlock_lab", "fetch_battery", "install_battery", "boot_robot"]
    print(f"  [Test 4] Backward Bootstrap -> Forward Verify: plan={bp['plan']} | pre_locked={still_locked} -> achieved={res_fwd['achieved']} -> {'OK' if ok_4 else 'FAIL'}")

    # [Test 5] Time-Token Decay & Auto-Eviction (Prevents Buildup Across Turns!)
    eng.set_goal("stale_subgoal", target_predicates=["never_done"], future_steps=2)
    d1 = eng.decay_and_prune_time_tokens(dt_steps=1.0)   # completed `boot_mission` evicted immediately! `stale_subgoal` decays ~0.846
    d2 = eng.decay_and_prune_time_tokens(dt_steps=12.0)  # `stale_subgoal` decays below prune_eps=0.15 -> evicted!
    ok_5 = ("boot_mission" in d1["evicted"]) and ("stale_subgoal" in d2["evicted"]) and (d2["active_count"] == 0)
    print(f"  [Test 5] Time-Token Decay & Auto-Eviction: step1_evicted={d1['evicted']} (rem={d1['remaining_energies']}), step2_evicted={d2['evicted']} (active={d2['active_count']}) -> {'OK' if ok_5 else 'FAIL'}")

    # [Test 6] Live AlphaEdit Readout on Real Model (`a local model`):
    # Wire `g_unverified_hyp` -> " Verify", `g_magic_reject` -> " Error", `g_achieved` -> " Done"
    # so the model's OWN weights physically resist false completion and magic steps!
    from transformers import AutoModelForCausalLM, AutoTokenizer
    print(f"  [Test 6] Live AlphaEdit Goal-Verification Readout on {model_id}...")
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=False, dtype=torch.float32).to(device).eval()

    spec = spectral_capacity_audit(model, verbose=False)
    best_layer = max(spec["layers"], key=lambda r: r["avg_headroom_pct"])
    L_idx = best_layer["layer"]
    target_mod = model.model.layers[L_idx].mlp.down_proj
    in_dim = target_mod.in_features

    anchors = ["The capital of France is", "Water boils at 100 degrees", "Two plus two equals", "Python is a programming"]
    anchor_ids = [tok(p, return_tensors="pt").input_ids.to(device) for p in anchors]
    K_list: List[torch.Tensor] = []
    hc = target_mod.register_forward_hook(lambda _m, inp, _o: K_list.append(inp[0].detach().float().reshape(-1, in_dim)))
    with torch.no_grad():
        for ids in anchor_ids:
            _ = model(ids)
    hc.remove()
    K_pres = torch.cat(K_list, dim=0)

    g_k = torch.Generator(device=device).manual_seed(20261208)
    Q_k, _ = torch.linalg.qr(torch.randn(in_dim, 2, generator=g_k, device=device), mode="reduced")
    k_magic, k_done = Q_k[:, 0] * 10.0, Q_k[:, 1] * 10.0

    W_lm = model.lm_head.weight.detach().float()
    id_verify = tok.encode(" Verify", add_special_tokens=False)[-1]
    id_done = tok.encode(" Done", add_special_tokens=False)[-1]
    id_paris = tok.encode(" Paris", add_special_tokens=False)[-1]
    id_london = tok.encode(" London", add_special_tokens=False)[-1]

    d_mag = (W_lm[id_verify] - W_lm[id_done]) / ((W_lm[id_verify] - W_lm[id_done]).norm() + 1e-12)
    d_ok = (W_lm[id_done] - W_lm[id_verify]) / ((W_lm[id_done] - W_lm[id_verify]).norm() + 1e-12)

    W0 = target_mod.weight.detach().float()
    B1, A1, _ = alpha_edit_linear(target_mod, K_pres, k_magic, torch.mv(W0, k_magic) + d_mag * 14.0, energy_keep=0.995)
    K2 = torch.cat([K_pres, k_magic.unsqueeze(0)], dim=0)
    B2, A2, _ = alpha_edit_linear(target_mod, K2, k_done, torch.mv(W0 + B1 @ A1, k_done) + d_ok * 14.0, energy_keep=0.995)

    base_snap = {f"model.layers.{L_idx}.mlp.down_proj.weight": target_mod.weight.detach().cpu().clone()}
    tx = WeightPatchTransaction(model)
    tx.add_rank_k_patch(f"model.layers.{L_idx}.mlp.down_proj", target_mod, torch.cat([B1, B2], dim=1), torch.cat([A1, A2], dim=0))
    accepted, anchor_kl = tx.commit_with_kl_guard(
        lambda m: torch.cat([m(input_ids=ids).logits[:, -1, :] for ids in anchor_ids], dim=0),
        max_anchor_kl=0.005,
    )
    edit_snap = {f"model.layers.{L_idx}.mlp.down_proj.weight": target_mod.weight.detach().cpu().clone()}
    lora_out = os.path.join(ROOT, "wsp_tools", "inkling_backward_goal_lora.safetensors")
    lora_st = export_diff_to_lora(base_snap, edit_snap, lora_out, rank=2)

    # Causal test: Magic-Step Rejected / Unverified Goal -> pulls strongly toward " Verify" (blocks premature " Done"!)
    # Forward-Verified Goal -> pulls strongly toward " Done"!
    live_g = {"mag": 0.0, "ok": 0.0}
    hp = target_mod.register_forward_pre_hook(
        lambda _m, inp: inp if (live_g["mag"] == 0.0 and live_g["ok"] == 0.0)
        else (inp[0].clone().index_put_((torch.arange(inp[0].shape[0], device=device), torch.full((inp[0].shape[0],), inp[0].shape[1] - 1, device=device)),
                                        inp[0][:, -1, :] + (live_g["mag"] * k_magic + live_g["ok"] * k_done).to(inp[0].dtype)),) + inp[1:]
    )
    ids_q = tok("Check goal status:", return_tensors="pt").input_ids.to(device)
    ids_p = tok("The capital of France is", return_tensors="pt").input_ids.to(device)
    with torch.no_grad():
        live_g.update({"mag": 1.0, "ok": 0.0})
        lg_m = model(ids_q).logits[0, -1]
        m_reject = float((lg_m[id_done] - lg_m[id_verify]).item())

        live_g.update({"mag": 0.0, "ok": 1.0})
        lg_d = model(ids_q).logits[0, -1]
        m_accept = float((lg_d[id_done] - lg_d[id_verify]).item())

        live_g.update({"mag": 0.0, "ok": 0.0})
        lg_p = model(ids_p).logits[0, -1]
        m_paris = float((lg_p[id_paris] - lg_p[id_london]).item())
    hp.remove()

    ok_6 = accepted and anchor_kl < 0.005 and m_reject < -30.0 and m_accept > 30.0 and m_paris > 3.0
    dsl_st = eng.verifier_dsl.stats()
    print(f"    DSL Verifier: {dsl_st['nonzero_params']} nnz weights ({dsl_st['sparsity_pct']}% sparse) | Layer L{L_idx} anchor_KL={anchor_kl:.2e} | LoRA={lora_st['size_kb']} KB")
    print(f"    Margin (' Done' - ' Verify'): magic_reject={m_reject:+.2f} vs forward_verified={m_accept:+.2f} (spread={m_accept - m_reject:+.2f}) | Paris={m_paris:+.2f} -> {'OK' if ok_6 else 'FAIL'}")

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return ok_1 and ok_2 and ok_3 and ok_4 and ok_5 and ok_6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--model", default="./local-model")
    args = ap.parse_args()
    sys.exit(0 if verify_all(args.model) else 1)


if __name__ == "__main__":
    main()
