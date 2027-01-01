"""Represent elapsed steps using an oscillator basis."""

from __future__ import annotations

import math


from typing import Any, Dict, Optional, Tuple

import torch

import torch.nn as nn


from .wsp_compiler import CircuitGraph, CompiledCircuit

from .wsp_fastweights import InLoopFastWeightBlock


class OrthogonalOscillatorBank(nn.Module):
    """8-band multi-scale neural clock (`16` floats = 8 `(cos, sin)` phasors).
    Fixed tick step `dt_unit` compiles into ONE exact orthogonal 16x16 matrix `R_tick` (`R^T R = I`).
    """

    PERIODS_SEC: Tuple[float, ...] = (0.25, 0.7, 1.8, 5.0, 20.0, 120.0, 900.0, 3600.0)

    def __init__(self, dt_unit: float = 0.05, periods: Optional[Tuple[float, ...]] = None):
        super().__init__()
        self.dt_unit = float(dt_unit)
        self.periods = tuple(periods) if periods is not None else self.PERIODS_SEC
        self.n_osc = len(self.periods)
        self.dim = 2 * self.n_osc
        R = torch.zeros(self.dim, self.dim, dtype=torch.float64)
        omegas = []
        for k, T_sec in enumerate(self.periods):
            w = 2.0 * math.pi / T_sec
            omegas.append(w)
            theta = w * self.dt_unit
            c, s = (math.cos(theta), math.sin(theta))
            R[2 * k, 2 * k] = c
            R[2 * k, 2 * k + 1] = -s
            R[2 * k + 1, 2 * k] = s
            R[2 * k + 1, 2 * k + 1] = c
        self.tick_linear = nn.Linear(self.dim, self.dim, bias=False).double()
        with torch.no_grad():
            self.tick_linear.weight.copy_(R)
        for p in self.tick_linear.parameters():
            p.requires_grad_(False)
        self.register_buffer("omegas", torch.tensor(omegas, dtype=torch.float64))
        self.register_buffer("state", self._init_phasors())
        self.elapsed_sec: float = 0.0
        self.tick_count: int = 0

    def _init_phasors(self) -> torch.Tensor:
        st = torch.zeros(self.dim, dtype=torch.float64)
        for k in range(self.n_osc):
            st[2 * k] = 1.0
        return st

    def reset(self) -> None:
        self.state.copy_(self._init_phasors().to(self.state.device))
        self.elapsed_sec = 0.0
        self.tick_count = 0

    @torch.no_grad()
    def pulse_ticks(self, n_ticks: int = 1) -> torch.Tensor:
        """Advance the internal clock by `n_ticks` fixed 50ms pulses using ONLY `tick_linear` matmuls!"""
        s = self.state.unsqueeze(0)
        for _ in range(n_ticks):
            s = self.tick_linear(s)
        self.state.copy_(s[0])
        self.tick_count += n_ticks
        self.elapsed_sec += n_ticks * self.dt_unit
        return self.state

    @torch.no_grad()
    def pulse_dt(self, dt_sec: float) -> torch.Tensor:
        """Advance by arbitrary continuous `dt_sec` via exact block-2x2 orthogonal rotation."""
        if dt_sec <= 0.0:
            return self.state
        thetas = self.omegas * float(dt_sec)
        cos_t = torch.cos(thetas)
        sin_t = torch.sin(thetas)
        c_old = self.state[0::2]
        s_old = self.state[1::2]
        c_new = cos_t * c_old - sin_t * s_old
        s_new = sin_t * c_old + cos_t * s_old
        self.state[0::2] = c_new
        self.state[1::2] = s_new
        self.elapsed_sec += float(dt_sec)
        self.tick_count += 1
        return self.state


def build_dsl_temporal_decoder(tau_sec: float = 30.0) -> CompiledCircuit:
    """Compile the Pulse Clock's entire temporal gate bank using our `wsp_compiler.CircuitGraph` DSL!

    Inputs [3]:
      0: `dt_since_write` (seconds since last memory write -> drives exact spline decay `exp(-dt/tau)`)
      1: `budget_frac`    (fraction of reasoning/token budget consumed in [0, 1])
      2: `silence_sec`    (continuous acoustic pause duration in seconds, e.g. microphone stream)

    Outputs [7]:
      0: `g_explore`   (1 if budget_frac < 0.65)
      1: `g_converge`  (1 if 0.65 <= budget_frac < 0.85)
      2: `g_wrapup`    (1 if budget_frac >= 0.85 -> triggers concise answer wrap-up!)
      3: `g_comma`     (1 if 0.30s <= silence_sec < 0.75s -> acoustic comma nudge!)
      4: `g_period`    (1 if 0.75s <= silence_sec < 1.60s -> acoustic period nudge!)
      5: `g_turn_end`  (1 if silence_sec >= 1.60s -> end-of-turn flush!)
      6: `time_decay`  (exact 25-knot PWL spline of `exp(-dt / tau_sec)` in (0, 1] for Fast Weights!)
    """
    g = CircuitGraph()
    dt_age, budget, silence = g.inputs("dt_age", "budget", "silence")
    ge_65 = g.step_ge(budget, 0.65, eps=0.001)
    ge_85 = g.step_ge(budget, 0.85, eps=0.001)
    g_explore = 1.0 - ge_65
    g_converge = ge_65 - ge_85
    g_wrapup = ge_85
    ge_30 = g.step_ge(silence, 0.3, eps=0.001)
    ge_75 = g.step_ge(silence, 0.75, eps=0.001)
    ge_160 = g.step_ge(silence, 1.6, eps=0.001)
    g_comma = ge_30 - ge_75
    g_period = ge_75 - ge_160
    g_turn_end = ge_160
    knots_x = [4.0 * tau_sec * k / 24.0 for k in range(25)]
    knots_y = [math.exp(-x / tau_sec) for x in knots_x]
    dt_clamped = g.min(g.max(dt_age, g.const(0.0)), g.const(4.0 * tau_sec))
    time_decay = g.pwl_table(dt_clamped, knots_x, knots_y)
    return g.compile([g_explore, g_converge, g_wrapup, g_comma, g_period, g_turn_end, time_decay])


class NeuralPulseClock(nn.Module):
    """Complete Internal Weight-Space Pulse Clock combining:
    - 8-band `OrthogonalOscillatorBank` (16 floats, exact R^T R = I)
    - DSL-compiled `CompiledCircuit` temporal & acoustic cadence gate decoder
    - Orthogonal residual-stream pulse injector (`Q_pulse`, exact 0.0 when dormant!)
    - Direct real-time decay coupling to `InLoopFastWeightBlock`!
    """

    PULSE_DIM = 23

    def __init__(self, hidden_size: int = 1024, dt_unit: float = 0.05, tau_sec: float = 30.0):
        super().__init__()
        self.hidden_size = hidden_size
        self.osc = OrthogonalOscillatorBank(dt_unit=dt_unit)
        self.decoder = build_dsl_temporal_decoder(tau_sec=tau_sec)
        g = torch.Generator().manual_seed(20261204)
        q, _ = torch.linalg.qr(
            torch.randn(hidden_size, self.PULSE_DIM, generator=g), mode="reduced"
        )
        self.register_buffer("Q_pulse", q.float())

    @torch.no_grad()
    def step(
        self,
        dt_sec: float = 0.05,
        budget_frac: float = 0.0,
        silence_sec: float = 0.0,
        fast_weights: Optional[InLoopFastWeightBlock] = None,
    ) -> Dict[str, Any]:
        """Advance the internal clock by `dt_sec`, evaluate DSL temporal gates, and optionally
        apply real-time exponential decay to `fast_weights`!
        """
        dev = self.Q_pulse.device
        osc_vec = self.osc.pulse_dt(dt_sec)
        dec_in = torch.tensor(
            [[float(dt_sec), float(budget_frac), float(silence_sec)]],
            dtype=torch.float64,
            device=dev,
        )
        gates = self.decoder(dec_in)[0]
        decay_val = float(gates[6].item())
        if fast_weights is not None and dt_sec > 0.0:
            fast_weights.W_fast.mul_(decay_val)
        pulse_vec = torch.cat([osc_vec, gates], dim=0)
        return {
            "elapsed_sec": round(self.osc.elapsed_sec, 4),
            "g_explore": float(gates[0].item()),
            "g_converge": float(gates[1].item()),
            "g_wrapup": float(gates[2].item()),
            "g_comma": float(gates[3].item()),
            "g_period": float(gates[4].item()),
            "g_turn_end": float(gates[5].item()),
            "time_decay": decay_val,
            "pulse_vec": pulse_vec,
        }

    @torch.no_grad()
    def residual_injection(
        self, pulse_vec: torch.Tensor, gate_mask: float = 1.0, scale: float = 1.0
    ) -> torch.Tensor:
        """Project `pulse_vec [23]` into the host model's private orthogonal pulse subspace `[hidden_size]`.
        EXACT `0.0e+00` when `gate_mask == 0.0`!
        """
        if gate_mask == 0.0:
            return torch.zeros(self.hidden_size, device=self.Q_pulse.device, dtype=torch.float32)
        return torch.mv(
            self.Q_pulse, pulse_vec.to(device=self.Q_pulse.device, dtype=torch.float32)
        ) * (gate_mask * scale)
