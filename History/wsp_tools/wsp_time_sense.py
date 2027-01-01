"""Dual-Clock Inner-Loop Sense of Time for Inkling-2-Mini (wsp_time_sense.py).

Gives a looped transformer BOTH a **Subjective Thought Clock** AND an **Objective World Clock**
directly inside its inner loop and weights — so the model genuinely perceives its OWN thought
speed as well as real-world time passing:

  1. Subjective Pulse Clock (`pulse_osc` — Thought Time):
     - Advances ONLY on internal thinking steps / inner-loop passes (`pass 0, 1, 2` & tokens).
     - Tracks `pulse_steps` (cognitive work done) and inner-loop rhythm (`g_explore`,
       `g_converge`, `g_wrapup`).
  2. Objective World Clock (`world_osc` — Real-World Wall Time):
     - Advances continuously with real wall-clock seconds (`dt_world_sec`), including idle
       real-world gaps while the user is away between turns!
     - Tracks perceptual time horizons (`g_instant < 2s`, `g_short_pause 2..30s`,
       `g_minutes 30s..10m`, `g_long_gap >= 10m`).
  3. Compiled Thought-Speed Gauge (`thought_speed = dPulse / dWorld`, steps/sec):
     - Compiled via `wsp_compiler.CircuitGraph` zero-cancellation nested-ReLU gates:
         * `g_idle_gap`   (thought_speed < 0.5 steps/s  : world moved while model was idle)
         * `g_slow_stall` (0.5 <= speed < 8.0 steps/s   : heavy compute / slow thinking)
         * `g_steady`     (8.0 <= speed < 40.0 steps/s  : normal conversational pace)
         * `g_fast_flow`  (speed >= 40.0 steps/s        : rapid effortless flow!)
  4. Dual-Age Episodic Fast Weights (`InLoopFastWeightBlock`):
     - Every episodic memory tracks BOTH real-world elapsed age (via compiled `exp(-dt_world/tau)`)
       AND subjective cognitive distance (how many thought steps ago it was written)!
  5. Closed-Form AlphaEdit Triple Semantic Readout (`wsp_spectral` + `wsp_surgery`):
     - Installs 3 orthogonal AlphaEdit readouts into the highest-headroom late layer with
       KL safety guard (`anchor_KL < 0.005`):
         * `g_wrapup`     (inner-loop budget wrap-up)
         * `g_long_gap`   (real-world absence awareness)
         * `g_slow_stall` (thought-speed bottleneck awareness!)

Usage:
    python wsp_tools/wsp_time_sense.py --verify
"""
from __future__ import annotations

import argparse
import gc
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from wsp_tools.inkling_loop_graft import MockInkling2LoopModel
from wsp_tools.wsp_compiler import CircuitGraph, CompiledCircuit
from wsp_tools.wsp_fastweights import InLoopFastWeightBlock
from wsp_tools.wsp_pulse_clock import OrthogonalOscillatorBank
from wsp_tools.wsp_spectral import export_diff_to_lora, spectral_capacity_audit
from wsp_tools.wsp_surgery import WeightPatchTransaction, alpha_edit_linear

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)


# ---------------------------------------------------------------------------
# 1. DSL-Compiled Dual-Clock Perceptual Time & Thought-Speed Decoder
# ---------------------------------------------------------------------------

def build_dual_clock_decoder(tau_world_sec: float = 30.0, tau_pulse_steps: float = 60.0) -> CompiledCircuit:
    """Compile the complete Dual-Clock (Pulse Time + World Time + Thought Speed) gate bank
    using `wsp_compiler.CircuitGraph` (exact zero-cancellation nested-ReLU clamps).

    Inputs [5]:
      0: `dt_world_sec`  (real-world seconds elapsed since last tick)
      1: `d_pulse_steps` (subjective thought steps / inner-loop passes since last tick)
      2: `budget_frac`   (inner-loop / thinking-budget fraction in [0, 1])
      3: `dt_gap_sec`    (wall-clock gap since previous user turn in seconds)
      4: `thought_speed` (EMA of dPulse / dWorld in thought-steps per real second)

    Outputs [13]:
      0..2  : `g_explore`, `g_converge`, `g_wrapup`         (subjective inner-loop rhythm)
      3..6  : `g_instant`, `g_short_pause`, `g_minutes`, `g_long_gap` (objective world gap)
      7..10 : `g_idle_gap`, `g_slow_stall`, `g_steady`, `g_fast_flow` (thought-speed sense!)
      11    : `world_decay`  (25-knot PWL spline `exp(-dt_world / tau_world_sec)`)
      12    : `pulse_decay`  (25-knot PWL spline `exp(-d_pulse / tau_pulse_steps)`)
    """
    g = CircuitGraph()
    dt_world, d_pulse, budget, dt_gap, speed = g.inputs(
        "dt_world", "d_pulse", "budget", "dt_gap", "speed"
    )

    # A) Subjective inner-loop / thinking-budget rhythm gates
    ge_65 = g.step_ge(budget, 0.65, eps=1e-3)
    ge_85 = g.step_ge(budget, 0.85, eps=1e-3)
    g_explore = 1.0 - ge_65
    g_converge = ge_65 - ge_85
    g_wrapup = ge_85

    # B) Objective real-world time-horizon gates
    ge_2 = g.step_ge(dt_gap, 2.0, eps=1e-2)
    ge_30 = g.step_ge(dt_gap, 30.0, eps=1e-2)
    ge_600 = g.step_ge(dt_gap, 600.0, eps=1e-1)
    g_instant = 1.0 - ge_2
    g_short_pause = ge_2 - ge_30
    g_minutes = ge_30 - ge_600
    g_long_gap = ge_600

    # C) Thought-Speed Gauge (dPulse / dWorld in thought-steps/sec)
    sp_05 = g.step_ge(speed, 0.5, eps=1e-2)
    sp_8 = g.step_ge(speed, 8.0, eps=1e-2)
    sp_40 = g.step_ge(speed, 40.0, eps=1e-1)
    g_idle_gap = 1.0 - sp_05
    g_slow_stall = sp_05 - sp_8
    g_steady = sp_8 - sp_40
    g_fast_flow = sp_40

    # D) Real-world decay spline exp(-dt_world / tau_world)
    wx = [4.0 * tau_world_sec * k / 24.0 for k in range(25)]
    wy = [math.exp(-x / tau_world_sec) for x in wx]
    w_clamped = g.min(g.max(dt_world, g.const(0.0)), g.const(4.0 * tau_world_sec))
    world_decay = g.pwl_table(w_clamped, wx, wy)

    # E) Subjective pulse decay spline exp(-d_pulse / tau_pulse)
    px = [4.0 * tau_pulse_steps * k / 24.0 for k in range(25)]
    py = [math.exp(-x / tau_pulse_steps) for x in px]
    p_clamped = g.min(g.max(d_pulse, g.const(0.0)), g.const(4.0 * tau_pulse_steps))
    pulse_decay = g.pwl_table(p_clamped, px, py)

    return g.compile([
        g_explore, g_converge, g_wrapup,
        g_instant, g_short_pause, g_minutes, g_long_gap,
        g_idle_gap, g_slow_stall, g_steady, g_fast_flow,
        world_decay, pulse_decay,
    ])


# ---------------------------------------------------------------------------
# 2. InnerLoopTimeSense — True Dual-Clock Module (Pulse Time + World Time!)
# ---------------------------------------------------------------------------

class InnerLoopTimeSense(nn.Module):
    """Persistent Dual-Clock internal sense-of-time module wired into Inkling-2's inner loop.

    State vector `time_vec [45]`:
      - 16 Subjective Pulse Oscillator phasors (`pulse_osc`: advances per thought/loop step!)
      - 16 Objective World Oscillator phasors  (`world_osc`: advances per real-world second!)
      - 13 DSL-compiled perceptual gates (rhythm + world gap + thought speed + dual decays)
    """

    TIME_DIM = 45  # 16 pulse + 16 world + 13 DSL gates

    def __init__(
        self,
        hidden_size: int = 2304,
        tau_world_sec: float = 30.0,
        tau_pulse_steps: float = 60.0,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.tau_world_sec = float(tau_world_sec)
        self.tau_pulse_steps = float(tau_pulse_steps)

        # Two independent orthogonal R^T R = I oscillator banks!
        # Subjective Pulse Bank: periods in thought-steps (4, 8, 16, 32, 128, 512, 2048, 16384 steps)
        self.pulse_osc = OrthogonalOscillatorBank(
            dt_unit=1.0,
            periods=(4.0, 8.0, 16.0, 32.0, 128.0, 512.0, 2048.0, 16384.0),
        )
        # Objective World Bank: periods in real wall-clock seconds (0.25s .. 3600s)
        self.world_osc = OrthogonalOscillatorBank(
            dt_unit=0.05,
            periods=(0.25, 0.5, 1.0, 2.0, 8.0, 30.0, 180.0, 3600.0),
        )
        self.osc = self.world_osc  # alias for compatibility

        self.decoder = build_dual_clock_decoder(
            tau_world_sec=self.tau_world_sec,
            tau_pulse_steps=self.tau_pulse_steps,
        )
        self.fast_weights = InLoopFastWeightBlock(hidden_size=hidden_size, n_neurons=32, d_val=32)

        g = torch.Generator().manual_seed(20261205)
        q, _ = torch.linalg.qr(torch.randn(hidden_size, self.TIME_DIM, generator=g), mode="reduced")
        self.register_buffer("Q_time", q.float())

        # Persistent Dual-Clock counters
        self.world_elapsed_sec: float = 0.0
        self.pulse_steps: float = 0.0
        self.turn_gap_sec: float = 0.0
        self.thought_speed_ema: float = 20.0  # thought-steps per real second
        self.last_state: Optional[Dict[str, Any]] = None
        self._event_meta: Dict[str, Dict[str, float]] = {}

    def reset_session(self) -> None:
        self.pulse_osc.reset()
        self.world_osc.reset()
        self.fast_weights.reset_fast_weights()
        self.world_elapsed_sec = 0.0
        self.pulse_steps = 0.0
        self.turn_gap_sec = 0.0
        self.thought_speed_ema = 20.0
        self.last_state = None
        self._event_meta.clear()

    @torch.no_grad()
    def calibrate_nullspace(
        self,
        lm_head_weight: torch.Tensor,
        exclude_basis: Optional[torch.Tensor] = None,
    ) -> Dict[str, float]:
        """Place `Q_time` inside the lowest-energy orthogonal subspace of `lm_head`
        (and strictly orthogonal to `exclude_basis` such as `WSPMotherboard.Q_bus`).
        """
        W = lm_head_weight.detach().float()
        cov = torch.matmul(W.T, W)
        evals, evecs = torch.linalg.eigh(cov)
        if exclude_basis is not None:
            Q_ex = exclude_basis.detach().float().to(W.device)
            pool = evecs[:, : min(W.shape[1], self.TIME_DIM + Q_ex.shape[1] + 16)]
            pool = pool - Q_ex @ (Q_ex.T @ pool)
            q_time, _ = torch.linalg.qr(pool, mode="reduced")
            q_time = q_time[:, : self.TIME_DIM].contiguous()
            cross = float(torch.matmul(Q_ex.T, q_time).abs().max().item())
        else:
            q_time = evecs[:, : self.TIME_DIM].contiguous()
            cross = 0.0
        self.Q_time.copy_(q_time.to(device=self.Q_time.device, dtype=self.Q_time.dtype))
        ratio = float(evals[: self.TIME_DIM].mean().item() / (evals.mean().item() + 1e-12))
        return {"nullspace_energy_ratio": ratio, "max_cross_orth": cross}

    @torch.no_grad()
    def advance_time(
        self,
        dt_world_sec: float,
        d_pulse_steps: float = 1.0,
        budget_frac: float = 0.0,
        dt_gap_sec: Optional[float] = None,
        decay_memory: bool = True,
        speed_ema_alpha: float = 1.0,
    ) -> Dict[str, Any]:
        """Advance BOTH the Objective World Clock (`dt_world_sec`) and the Subjective Pulse Clock
        (`d_pulse_steps`), compute live `thought_speed = dPulse / dWorld`, decay episodic Fast
        Weights cleanly along real-world & cognitive axes, and decode all 13 perceptual gates!
        """
        dev = self.Q_time.device
        dt_w = max(0.0, float(dt_world_sec))
        dp = max(0.0, float(d_pulse_steps))
        if dt_gap_sec is not None:
            self.turn_gap_sec = max(0.0, float(dt_gap_sec))

        # Advance both orthogonal clocks independently
        p_vec = self.pulse_osc.pulse_dt(dp)
        w_vec = self.world_osc.pulse_dt(dt_w)
        self.pulse_steps += dp
        self.world_elapsed_sec += dt_w

        # Compute instantaneous thought speed (subjective thoughts per objective world second!)
        inst_speed = (dp / dt_w) if dt_w > 1e-6 else (100.0 if dp > 0.0 else 0.0)
        a = min(1.0, max(0.0, float(speed_ema_alpha)))
        self.thought_speed_ema = a * inst_speed + (1.0 - a) * self.thought_speed_ema

        dec_in = torch.tensor(
            [[
                min(dt_w, 4.0 * self.tau_world_sec),
                min(dp, 4.0 * self.tau_pulse_steps),
                float(budget_frac),
                float(self.turn_gap_sec),
                float(self.thought_speed_ema),
            ]],
            dtype=torch.float64,
            device=dev,
        )
        gates = self.decoder(dec_in)[0]  # [13]
        w_decay = float(gates[11].item())
        p_decay = float(gates[12].item())

        # Apply exact compiled real-world decay to value channel 0 (world-age channel)
        # and exact compiled pulse-step decay to value channel 1 (cognitive-age channel)!
        if decay_memory and (dt_w > 0.0 or dp > 0.0):
            # World-time decay on row 0 of W_fast (subdivided cleanly if dt_w > 4*tau_world)
            if dt_w > 0.0:
                if dt_w <= 4.0 * self.tau_world_sec:
                    self.fast_weights.W_fast[0, :].mul_(w_decay)
                else:
                    rem = dt_w
                    while rem > 0.0:
                        chunk = min(rem, self.tau_world_sec)
                        c_in = torch.tensor([[chunk, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float64, device=dev)
                        self.fast_weights.W_fast[0, :].mul_(float(self.decoder(c_in)[0, 11].item()))
                        rem -= chunk
            # Subjective pulse-step decay on row 1 of W_fast
            if dp > 0.0:
                if dp <= 4.0 * self.tau_pulse_steps:
                    self.fast_weights.W_fast[1, :].mul_(p_decay)
                else:
                    rem = dp
                    while rem > 0.0:
                        chunk = min(rem, self.tau_pulse_steps)
                        c_in = torch.tensor([[0.0, chunk, 0.0, 0.0, 0.0]], dtype=torch.float64, device=dev)
                        self.fast_weights.W_fast[1, :].mul_(float(self.decoder(c_in)[0, 12].item()))
                        rem -= chunk

        time_vec = torch.cat([p_vec, w_vec, gates], dim=0)  # [45]
        speed_mode = (
            "fast_flow" if gates[10].item() > 0.5
            else "steady" if gates[9].item() > 0.5
            else "slow_stall" if gates[8].item() > 0.5
            else "idle_gap"
        )
        st = {
            "world_elapsed_sec": round(self.world_elapsed_sec, 4),
            "pulse_steps": round(self.pulse_steps, 2),
            "thought_speed_hz": round(self.thought_speed_ema, 3),
            "speed_mode": speed_mode,
            "turn_gap_sec": round(self.turn_gap_sec, 4),
            "budget_frac": round(float(budget_frac), 4),
            "g_explore": float(gates[0].item()),
            "g_converge": float(gates[1].item()),
            "g_wrapup": float(gates[2].item()),
            "g_instant": float(gates[3].item()),
            "g_short_pause": float(gates[4].item()),
            "g_minutes": float(gates[5].item()),
            "g_long_gap": float(gates[6].item()),
            "g_idle_gap": float(gates[7].item()),
            "g_slow_stall": float(gates[8].item()),
            "g_steady": float(gates[9].item()),
            "g_fast_flow": float(gates[10].item()),
            "world_decay": w_decay,
            "pulse_decay": p_decay,
            "time_vec": time_vec,
        }
        self.last_state = st
        return st

    @torch.no_grad()
    def record_episodic_event(self, name: str, payload_val: float = 100.0) -> None:
        """Bind a named episodic event with BOTH a world-age channel (slot 0) AND a
        subjective pulse-age channel (slot 1), plus oscillator phase stamps!
        """
        k = self.fast_weights._key_for_var(name)
        v = torch.zeros(self.fast_weights.d_val, dtype=torch.float64, device=self.fast_weights.W_fast.device)
        v[0] = float(payload_val)   # decays strictly with REAL WORLD TIME!
        v[1] = float(payload_val)   # decays strictly with SUBJECTIVE PULSE STEPS!
        v[2:18] = self.world_osc.state.to(device=v.device, dtype=torch.float64)
        self.fast_weights.delta_rule_write(k, v, write_gate=1.0, decay=1.0)
        self._event_meta[name] = {"amp0": abs(float(payload_val))}

    @torch.no_grad()
    def query_episodic_event(self, name: str) -> Dict[str, float]:
        """Recover BOTH real-world elapsed age (seconds) AND subjective cognitive age (thought steps)
        directly from the active Fast-Weight amplitudes!
        """
        k = self.fast_weights._key_for_var(name)
        v = self.fast_weights.fast_read(k)
        amp0 = self._event_meta.get(name, {}).get("amp0", 100.0)
        amp_w = abs(float(v[0].item()))
        amp_p = abs(float(v[1].item()))
        rw = max(1e-9, min(1.0, amp_w / max(1e-9, amp0)))
        rp = max(1e-9, min(1.0, amp_p / max(1e-9, amp0)))
        return {
            "world_amp": round(amp_w, 4),
            "pulse_amp": round(amp_p, 4),
            "world_age_sec": round(-self.tau_world_sec * math.log(rw), 2),
            "pulse_age_steps": round(-self.tau_pulse_steps * math.log(rp), 2),
        }

    @torch.no_grad()
    def residual_injection(self, time_vec: torch.Tensor, gate_mask: float = 1.0, scale: float = 1.0) -> torch.Tensor:
        if gate_mask == 0.0:
            return torch.zeros(self.hidden_size, device=self.Q_time.device, dtype=torch.float32)
        return torch.mv(self.Q_time, time_vec.to(device=self.Q_time.device, dtype=torch.float32)) * (gate_mask * scale)


# ---------------------------------------------------------------------------
# 3. End-to-End Dual-Clock Verification Suite (Local RTX 5000)
# ---------------------------------------------------------------------------

def verify_all(model_id: str = "./local-model") -> bool:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n=== Inkling-2 Dual-Clock Sense-of-Time Verification ({device}) ===")

    # --- Test 1: Dual Orthogonal Oscillator Stability & Thought-Speed Modes ---
    ts = InnerLoopTimeSense(hidden_size=256, tau_world_sec=30.0, tau_pulse_steps=60.0).to(device)
    ts.pulse_osc.pulse_ticks(10_000)
    ts.world_osc.pulse_ticks(10_000)
    p_drift = float((ts.pulse_osc.state.view(-1, 2).norm(dim=-1) - 1.0).abs().max().item())
    w_drift = float((ts.world_osc.state.view(-1, 2).norm(dim=-1) - 1.0).abs().max().item())
    ts.reset_session()

    s_fast = ts.advance_time(dt_world_sec=0.015, d_pulse_steps=1.0, budget_frac=0.20, dt_gap_sec=0.5, decay_memory=False)   # 66.7 steps/s -> fast_flow!
    s_steady = ts.advance_time(dt_world_sec=0.05, d_pulse_steps=1.0, budget_frac=0.70, dt_gap_sec=10.0, decay_memory=False) # 20.0 steps/s -> steady!
    s_slow = ts.advance_time(dt_world_sec=0.40, d_pulse_steps=1.0, budget_frac=0.92, dt_gap_sec=120.0, decay_memory=False)  # 2.5 steps/s  -> slow_stall!
    s_idle = ts.advance_time(dt_world_sec=900.0, d_pulse_steps=0.0, budget_frac=0.0, dt_gap_sec=900.0, decay_memory=False)  # 0.0 steps/s  -> idle_gap!

    ok_1 = (
        p_drift < 1e-10 and w_drift < 1e-10
        and s_fast["speed_mode"] == "fast_flow"
        and s_steady["speed_mode"] == "steady"
        and s_slow["speed_mode"] == "slow_stall"
        and s_idle["speed_mode"] == "idle_gap" and s_idle["g_long_gap"] > 0.99
    )
    dsl_st = ts.decoder.stats()
    print(f"  [Test 1] Dual-Clock DSL ({dsl_st['nonzero_params']} nnz weights, {dsl_st['sparsity_pct']}% sparse) "
          f"| 10k drift: pulse={p_drift:.2e}, world={w_drift:.2e}")
    print(f"    Thought-speed sensing: 66.7Hz={s_fast['speed_mode']}, 20Hz={s_steady['speed_mode']}, "
          f"2.5Hz={s_slow['speed_mode']}, 0Hz(15m)={s_idle['speed_mode']} -> {'OK' if ok_1 else 'FAIL'}")

    # --- Test 2: Decoupled World-Age vs Subjective Cognitive-Age Recovery ---
    # Event A: 30s real world passed, ONLY 3 thought steps (user paused silently!)
    # Event B: 1s real world passed, 30 rapid thought steps (fast deep reasoning!)
    ts.reset_session()
    ts.record_episodic_event("idle_pause_event", payload_val=100.0)
    ts.advance_time(dt_world_sec=30.0, d_pulse_steps=3.0)
    q_pause = ts.query_episodic_event("idle_pause_event")

    ts.reset_session()
    ts.record_episodic_event("fast_think_event", payload_val=100.0)
    ts.advance_time(dt_world_sec=1.0, d_pulse_steps=30.0)
    q_think = ts.query_episodic_event("fast_think_event")

    ok_2 = (
        abs(q_pause["world_age_sec"] - 30.0) < 0.8 and abs(q_pause["pulse_age_steps"] - 3.0) < 0.5
        and abs(q_think["world_age_sec"] - 1.0) < 0.3 and abs(q_think["pulse_age_steps"] - 30.0) < 1.0
    )
    print(f"  [Test 2] Dual-Age Episodic Memory (World Age vs Thought Steps):")
    print(f"    Quiet 30s pause (3 thoughts)  -> world_age={q_pause['world_age_sec']:.2f}s, pulse_age={q_pause['pulse_age_steps']:.2f} steps")
    print(f"    Fast 1s burst  (30 thoughts)  -> world_age={q_think['world_age_sec']:.2f}s, pulse_age={q_think['pulse_age_steps']:.2f} steps -> {'OK' if ok_2 else 'FAIL'}")

    # --- Test 3: Live AlphaEdit Triple Time-Sense Readout (Wrap-Up + World Gap + Thought-Speed Stall!) ---
    from transformers import AutoModelForCausalLM, AutoTokenizer
    print(f"  [Test 3] Live AlphaEdit Triple Time-Sense Calibration on {model_id}...")
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=False, dtype=torch.float32).to(device).eval()

    spec = spectral_capacity_audit(model, verbose=False)
    best_layer = max(spec["layers"], key=lambda r: r["avg_headroom_pct"])
    L_idx = best_layer["layer"]
    target_mod = model.model.layers[L_idx].mlp.down_proj
    in_dim = target_mod.in_features
    out_dim = target_mod.out_features

    anchor_prompts = [
        "The capital of France is",
        "Water boils at 100 degrees",
        "The chemical symbol for gold is",
        "Python is a programming",
        "Two plus two equals",
    ]
    anchor_ids = [tok(p, return_tensors="pt").input_ids.to(device) for p in anchor_prompts]
    K_pres_list: List[torch.Tensor] = []

    def _cap_in(_m, inp, _out):
        K_pres_list.append(inp[0].detach().float().reshape(-1, in_dim))

    hc = target_mod.register_forward_hook(_cap_in)
    with torch.no_grad():
        for ids in anchor_ids:
            _ = model(ids)
    hc.remove()
    K_pres = torch.cat(K_pres_list, dim=0)

    # 3 mutually orthogonal private time-sense keys: wrapup, world_long_gap, slow_thought_stall
    g_k = torch.Generator(device=device).manual_seed(20261207)
    Q_k, _ = torch.linalg.qr(torch.randn(in_dim, 3, generator=g_k, device=device), mode="reduced")
    k_wrap, k_gap, k_stall = Q_k[:, 0] * 10.0, Q_k[:, 1] * 10.0, Q_k[:, 2] * 10.0

    W_lm = model.lm_head.weight.detach().float()
    id_nl = tok.encode("\n", add_special_tokens=False)[-1]
    id_wait = tok.encode(" Wait", add_special_tokens=False)[-1]
    id_welcome = tok.encode(" Welcome", add_special_tokens=False)[-1]
    id_yes = tok.encode(" yes", add_special_tokens=False)[-1]
    id_short = tok.encode(" Briefly", add_special_tokens=False)[-1]
    id_detail = tok.encode(" detailed", add_special_tokens=False)[-1]
    id_paris = tok.encode(" Paris", add_special_tokens=False)[-1]
    id_london = tok.encode(" London", add_special_tokens=False)[-1]

    def _unit(v):
        return v / (v.norm() + 1e-12)

    d_wrap = _unit(W_lm[id_nl] - W_lm[id_wait])
    d_gap = _unit(W_lm[id_welcome] - W_lm[id_yes])
    d_stall = _unit(W_lm[id_short] - W_lm[id_detail])

    W0 = target_mod.weight.detach().float()
    B1, A1, _ = alpha_edit_linear(target_mod, K_pres, k_wrap, torch.mv(W0, k_wrap) + d_wrap * 14.0, energy_keep=0.995)
    K2 = torch.cat([K_pres, k_wrap.unsqueeze(0)], dim=0)
    B2, A2, _ = alpha_edit_linear(target_mod, K2, k_gap, torch.mv(W0 + B1 @ A1, k_gap) + d_gap * 14.0, energy_keep=0.995)
    K3 = torch.cat([K2, k_gap.unsqueeze(0)], dim=0)
    B3, A3, _ = alpha_edit_linear(target_mod, K3, k_stall, torch.mv(W0 + B1 @ A1 + B2 @ A2, k_stall) + d_stall * 14.0, energy_keep=0.995)

    B_all = torch.cat([B1, B2, B3], dim=1)
    A_all = torch.cat([A1, A2, A3], dim=0)

    base_snap = {f"model.layers.{L_idx}.mlp.down_proj.weight": target_mod.weight.detach().cpu().clone()}
    tx = WeightPatchTransaction(model)
    tx.add_rank_k_patch(f"model.layers.{L_idx}.mlp.down_proj", target_mod, B_all, A_all)
    accepted, anchor_kl = tx.commit_with_kl_guard(
        lambda m: torch.cat([m(input_ids=ids).logits[:, -1, :] for ids in anchor_ids], dim=0),
        max_anchor_kl=0.005,
    )
    edit_snap = {f"model.layers.{L_idx}.mlp.down_proj.weight": target_mod.weight.detach().cpu().clone()}
    lora_out = os.path.join(ROOT, "wsp_tools", "inkling_dual_clock_lora.safetensors")
    lora_st = export_diff_to_lora(base_snap, edit_snap, lora_out, rank=3)

    # Live causal verification of ALL 3 independent time senses!
    ts_live = InnerLoopTimeSense(hidden_size=out_dim).to(device)
    live_g = {"w": 0.0, "g": 0.0, "s": 0.0}

    def _inj(_m, inp):
        if live_g["w"] == 0.0 and live_g["g"] == 0.0 and live_g["s"] == 0.0:
            return inp
        x = inp[0].clone()
        x[:, -1, :] = x[:, -1, :] + (live_g["w"] * k_wrap + live_g["g"] * k_gap + live_g["s"] * k_stall).to(x.dtype)
        return (x,) + inp[1:]

    hp = target_mod.register_forward_pre_hook(_inj)
    ids_think = tok("Let me think about this step by step.", return_tensors="pt").input_ids.to(device)
    ids_hi = tok("Hello again!", return_tensors="pt").input_ids.to(device)
    ids_paris = tok("The capital of France is", return_tensors="pt").input_ids.to(device)

    with torch.no_grad():
        # 1) Fast thought flow (60Hz) vs Slow bottleneck stall (2Hz) -> shifts toward concise " Briefly"!
        st_f = ts_live.advance_time(0.015, 1.0, budget_frac=0.2, dt_gap_sec=0.5)
        live_g.update({"w": st_f["g_wrapup"], "g": st_f["g_long_gap"], "s": st_f["g_slow_stall"]})
        m_fast = float((model(ids_think).logits[0, -1, id_short] - model(ids_think).logits[0, -1, id_detail]).item())

        st_s = ts_live.advance_time(0.50, 1.0, budget_frac=0.2, dt_gap_sec=0.5)
        live_g.update({"w": st_s["g_wrapup"], "g": st_s["g_long_gap"], "s": st_s["g_slow_stall"]})
        m_slow = float((model(ids_think).logits[0, -1, id_short] - model(ids_think).logits[0, -1, id_detail]).item())

        # 2) Budget wrapup 20% -> 92%
        st_l = ts_live.advance_time(0.02, 1.0, budget_frac=0.92, dt_gap_sec=0.5)
        live_g.update({"w": st_l["g_wrapup"], "g": st_l["g_long_gap"], "s": st_l["g_slow_stall"]})
        m_wrap = float((model(ids_think).logits[0, -1, id_nl] - model(ids_think).logits[0, -1, id_wait]).item())

        # 3) 15-min world gap
        st_g = ts_live.advance_time(900.0, 0.0, budget_frac=0.2, dt_gap_sec=900.0)
        live_g.update({"w": st_g["g_wrapup"], "g": st_g["g_long_gap"], "s": st_g["g_slow_stall"]})
        m_gap = float((model(ids_hi).logits[0, -1, id_welcome] - model(ids_hi).logits[0, -1, id_yes]).item())

        # 4) Factual anchor untouched
        live_g.update({"w": 0.0, "g": 0.0, "s": 0.0})
        m_paris = float((model(ids_paris).logits[0, -1, id_paris] - model(ids_paris).logits[0, -1, id_london]).item())
    hp.remove()

    ok_3 = accepted and anchor_kl < 0.005 and (m_slow - m_fast) > 20.0 and m_wrap > 50.0 and m_gap > 40.0 and m_paris > 3.0
    print(f"    Layer L{L_idx} | accepted={accepted} | anchor_KL={anchor_kl:.2e} | LoRA={lora_st['size_kb']} KB")
    print(f"    Thought-speed stall (' Briefly' - ' detailed'): 67Hz ({m_fast:+.2f}) -> 2Hz ({m_slow:+.2f}, delta={m_slow - m_fast:+.2f})")
    print(f"    Wrap-up ({m_wrap:+.2f}) | 15m World Gap ({m_gap:+.2f}) | Paris Anchor ({m_paris:+.2f}) -> {'OK' if ok_3 else 'FAIL'}")

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return ok_1 and ok_2 and ok_3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--model", default="./local-model")
    args = ap.parse_args()
    sys.exit(0 if verify_all(args.model) else 1)


if __name__ == "__main__":
    main()
