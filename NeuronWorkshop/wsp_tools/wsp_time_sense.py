"""Represent wall time and step count on separate internal clocks."""

from __future__ import annotations


import math


from typing import Any, Dict, Optional

import torch

import torch.nn as nn


from .wsp_compiler import CircuitGraph, CompiledCircuit

from .wsp_fastweights import InLoopFastWeightBlock

from .wsp_pulse_clock import OrthogonalOscillatorBank


def build_dual_clock_decoder(
    tau_world_sec: float = 30.0, tau_pulse_steps: float = 60.0
) -> CompiledCircuit:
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
    ge_65 = g.step_ge(budget, 0.65, eps=0.001)
    ge_85 = g.step_ge(budget, 0.85, eps=0.001)
    g_explore = 1.0 - ge_65
    g_converge = ge_65 - ge_85
    g_wrapup = ge_85
    ge_2 = g.step_ge(dt_gap, 2.0, eps=0.01)
    ge_30 = g.step_ge(dt_gap, 30.0, eps=0.01)
    ge_600 = g.step_ge(dt_gap, 600.0, eps=0.1)
    g_instant = 1.0 - ge_2
    g_short_pause = ge_2 - ge_30
    g_minutes = ge_30 - ge_600
    g_long_gap = ge_600
    sp_05 = g.step_ge(speed, 0.5, eps=0.01)
    sp_8 = g.step_ge(speed, 8.0, eps=0.01)
    sp_40 = g.step_ge(speed, 40.0, eps=0.1)
    g_idle_gap = 1.0 - sp_05
    g_slow_stall = sp_05 - sp_8
    g_steady = sp_8 - sp_40
    g_fast_flow = sp_40
    wx = [4.0 * tau_world_sec * k / 24.0 for k in range(25)]
    wy = [math.exp(-x / tau_world_sec) for x in wx]
    w_clamped = g.min(g.max(dt_world, g.const(0.0)), g.const(4.0 * tau_world_sec))
    world_decay = g.pwl_table(w_clamped, wx, wy)
    px = [4.0 * tau_pulse_steps * k / 24.0 for k in range(25)]
    py = [math.exp(-x / tau_pulse_steps) for x in px]
    p_clamped = g.min(g.max(d_pulse, g.const(0.0)), g.const(4.0 * tau_pulse_steps))
    pulse_decay = g.pwl_table(p_clamped, px, py)
    return g.compile(
        [
            g_explore,
            g_converge,
            g_wrapup,
            g_instant,
            g_short_pause,
            g_minutes,
            g_long_gap,
            g_idle_gap,
            g_slow_stall,
            g_steady,
            g_fast_flow,
            world_decay,
            pulse_decay,
        ]
    )


class InnerLoopTimeSense(nn.Module):
    """Persistent Dual-Clock internal sense-of-time module wired into Inkling-2's inner loop.

    State vector `time_vec [45]`:
      - 16 Subjective Pulse Oscillator phasors (`pulse_osc`: advances per thought/loop step!)
      - 16 Objective World Oscillator phasors  (`world_osc`: advances per real-world second!)
      - 13 DSL-compiled perceptual gates (rhythm + world gap + thought speed + dual decays)
    """

    TIME_DIM = 45

    def __init__(
        self, hidden_size: int = 2304, tau_world_sec: float = 30.0, tau_pulse_steps: float = 60.0
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.tau_world_sec = float(tau_world_sec)
        self.tau_pulse_steps = float(tau_pulse_steps)
        self.pulse_osc = OrthogonalOscillatorBank(
            dt_unit=1.0, periods=(4.0, 8.0, 16.0, 32.0, 128.0, 512.0, 2048.0, 16384.0)
        )
        self.world_osc = OrthogonalOscillatorBank(
            dt_unit=0.05, periods=(0.25, 0.5, 1.0, 2.0, 8.0, 30.0, 180.0, 3600.0)
        )
        self.osc = self.world_osc
        self.decoder = build_dual_clock_decoder(
            tau_world_sec=self.tau_world_sec, tau_pulse_steps=self.tau_pulse_steps
        )
        self.fast_weights = InLoopFastWeightBlock(hidden_size=hidden_size, n_neurons=32, d_val=32)
        g = torch.Generator().manual_seed(20261205)
        q, _ = torch.linalg.qr(torch.randn(hidden_size, self.TIME_DIM, generator=g), mode="reduced")
        self.register_buffer("Q_time", q.float())
        self.world_elapsed_sec: float = 0.0
        self.pulse_steps: float = 0.0
        self.turn_gap_sec: float = 0.0
        self.thought_speed_ema: float = 20.0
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
        self, lm_head_weight: torch.Tensor, exclude_basis: Optional[torch.Tensor] = None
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
        p_vec = self.pulse_osc.pulse_dt(dp)
        w_vec = self.world_osc.pulse_dt(dt_w)
        self.pulse_steps += dp
        self.world_elapsed_sec += dt_w
        inst_speed = dp / dt_w if dt_w > 1e-06 else 100.0 if dp > 0.0 else 0.0
        a = min(1.0, max(0.0, float(speed_ema_alpha)))
        self.thought_speed_ema = a * inst_speed + (1.0 - a) * self.thought_speed_ema
        dec_in = torch.tensor(
            [
                [
                    min(dt_w, 4.0 * self.tau_world_sec),
                    min(dp, 4.0 * self.tau_pulse_steps),
                    float(budget_frac),
                    float(self.turn_gap_sec),
                    float(self.thought_speed_ema),
                ]
            ],
            dtype=torch.float64,
            device=dev,
        )
        gates = self.decoder(dec_in)[0]
        w_decay = float(gates[11].item())
        p_decay = float(gates[12].item())
        if decay_memory and (dt_w > 0.0 or dp > 0.0):
            if dt_w > 0.0:
                if dt_w <= 4.0 * self.tau_world_sec:
                    self.fast_weights.W_fast[0, :].mul_(w_decay)
                else:
                    rem = dt_w
                    while rem > 0.0:
                        chunk = min(rem, self.tau_world_sec)
                        c_in = torch.tensor(
                            [[chunk, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float64, device=dev
                        )
                        self.fast_weights.W_fast[0, :].mul_(float(self.decoder(c_in)[0, 11].item()))
                        rem -= chunk
            if dp > 0.0:
                if dp <= 4.0 * self.tau_pulse_steps:
                    self.fast_weights.W_fast[1, :].mul_(p_decay)
                else:
                    rem = dp
                    while rem > 0.0:
                        chunk = min(rem, self.tau_pulse_steps)
                        c_in = torch.tensor(
                            [[0.0, chunk, 0.0, 0.0, 0.0]], dtype=torch.float64, device=dev
                        )
                        self.fast_weights.W_fast[1, :].mul_(float(self.decoder(c_in)[0, 12].item()))
                        rem -= chunk
        time_vec = torch.cat([p_vec, w_vec, gates], dim=0)
        speed_mode = (
            "fast_flow"
            if gates[10].item() > 0.5
            else "steady"
            if gates[9].item() > 0.5
            else "slow_stall"
            if gates[8].item() > 0.5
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
        v = torch.zeros(
            self.fast_weights.d_val, dtype=torch.float64, device=self.fast_weights.W_fast.device
        )
        v[0] = float(payload_val)
        v[1] = float(payload_val)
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
        rw = max(1e-09, min(1.0, amp_w / max(1e-09, amp0)))
        rp = max(1e-09, min(1.0, amp_p / max(1e-09, amp0)))
        return {
            "world_amp": round(amp_w, 4),
            "pulse_amp": round(amp_p, 4),
            "world_age_sec": round(-self.tau_world_sec * math.log(rw), 2),
            "pulse_age_steps": round(-self.tau_pulse_steps * math.log(rp), 2),
        }

    @torch.no_grad()
    def residual_injection(
        self, time_vec: torch.Tensor, gate_mask: float = 1.0, scale: float = 1.0
    ) -> torch.Tensor:
        if gate_mask == 0.0:
            return torch.zeros(self.hidden_size, device=self.Q_time.device, dtype=torch.float32)
        return torch.mv(
            self.Q_time, time_vec.to(device=self.Q_time.device, dtype=torch.float32)
        ) * (gate_mask * scale)
