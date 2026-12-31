"""Compile and evaluate a bounded numeric expression or sample a function at multiple points."""

from __future__ import annotations

import math


import re


import time

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

import torch

import torch.nn as nn

import torch.nn.functional as F


class _ReGLUBuilder:
    """Compiles exact analytical neurons of a standard Transformer Gated-MLP (ReGLU):
        y = W_down @ (ReLU(W_gate @ x + b_gate) * (W_up @ x + b_up))

    Key primitives (exact to IEEE-754 float32, ZERO magnitude leakage):
      - add_relu(w_g, b_g, w_out)               : plain ReLU(w_g @ x + b_g)  [sets b_up = 1.0]
      - add_gated_linear(gate_idx, w_u, b_u, w_out) : g * (w_u @ x + b_u) for ANY unbounded value!
      - add_product(idx_a, idx_b, w_out)        : exact a * b for ANY reals a, b in 2 neurons!
      - add_square(idx_a, w_out)                : exact a^2 in 2 neurons!
      - add_step_ge(w_g, thr, eps, w_out)       : crisp indicator 1[expr >= thr] in 2 neurons!
    """

    def __init__(self, in_dim: int, out_dim: int):
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.g_w: List[Dict[int, float]] = []
        self.g_b: List[float] = []
        self.u_w: List[Dict[int, float]] = []
        self.u_b: List[float] = []
        self.d_w: List[Dict[int, float]] = []

    def add(
        self,
        gate_w: Dict[int, float],
        gate_b: float,
        up_w: Dict[int, float],
        up_b: float,
        down_w: Dict[int, float],
    ) -> int:
        idx = len(self.g_b)
        self.g_w.append(gate_w)
        self.g_b.append(float(gate_b))
        self.u_w.append(up_w)
        self.u_b.append(float(up_b))
        self.d_w.append(down_w)
        return idx

    def add_relu(self, gate_w: Dict[int, float], gate_b: float, down_w: Dict[int, float]) -> None:
        self.add(gate_w, gate_b, {}, 1.0, down_w)

    def add_linear(self, up_w: Dict[int, float], up_b: float, down_w: Dict[int, float]) -> None:
        """Unconditional linear pass: ReLU(1.0) * (up_w @ x + up_b)."""
        self.add({}, 1.0, up_w, up_b, down_w)

    def add_gated(
        self,
        gate_w: Dict[int, float],
        gate_b: float,
        up_w: Dict[int, float],
        up_b: float,
        down_w: Dict[int, float],
    ) -> None:
        """Exact ReLU(gate) * (up_w @ x + up_b): zero when gate<=0, exact unbounded up when gate==1!"""
        self.add(gate_w, gate_b, up_w, up_b, down_w)

    def add_product(
        self,
        a_w: Dict[int, float],
        b_w: Dict[int, float],
        down_w: Dict[int, float],
        a_b: float = 0.0,
        b_b: float = 0.0,
    ) -> None:
        """Exact (a_w@x + a_b) * (b_w@x + b_b) for ALL real numbers using 2 ReGLU neurons!
        ReLU(A) * B + ReLU(-A) * (-B) = (ReLU(A) - ReLU(-A)) * B = A * B.
        """
        self.add(a_w, a_b, b_w, b_b, down_w)
        self.add(
            {k: -v for k, v in a_w.items()}, -a_b, {k: -v for k, v in b_w.items()}, -b_b, down_w
        )

    def add_step_ge(
        self, expr_w: Dict[int, float], thr: float, eps: float, down_w: Dict[int, float]
    ) -> None:
        """Crisp step indicator 1[expr >= thr] (ramping over [thr - eps, thr]) in 2 ReLU neurons."""
        inv_e = 1.0 / eps
        sw = {k: v * inv_e for k, v in expr_w.items()}
        self.add_relu(sw, -(thr - eps) * inv_e, down_w)
        self.add_relu(sw, -thr * inv_e, {k: -v for k, v in down_w.items()})

    def build(self) -> "ReGLULayer":
        hid = len(self.g_b)
        layer = ReGLULayer(self.in_dim, hid, self.out_dim).double()
        with torch.no_grad():
            layer.w_gate.weight.zero_()
            layer.w_gate.bias.zero_()
            layer.w_up.weight.zero_()
            layer.w_up.bias.zero_()
            layer.w_down.weight.zero_()
            for i in range(hid):
                for c, v in self.g_w[i].items():
                    layer.w_gate.weight[i, c] = v
                layer.w_gate.bias[i] = self.g_b[i]
                for c, v in self.u_w[i].items():
                    layer.w_up.weight[i, c] = v
                layer.w_up.bias[i] = self.u_b[i]
                for r, v in self.d_w[i].items():
                    layer.w_down.weight[r, i] = v
        for p in layer.parameters():
            p.requires_grad_(False)
        return layer


class ExactStepBank(nn.Module):
    """Zero-cancellation pure-ReLU step indicator bank:
        ind(x) = 1.0 - ReLU(1.0 - ReLU(scale * x + bias))
    Unlike 1-layer `ReLU(z) - ReLU(z-1)` (which cancels large numbers when x >> thr),
    nested `1 - ReLU(1 - ReLU(z))` evaluates to EXACT IEEE-754 `1.0` for all x >= thr
    up to 10^300 with ZERO floating-point cancellation!
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        rows: List[Tuple[int, float, float, Dict[int, float]]],
        base_out: Dict[int, float],
    ):
        super().__init__()
        n = len(rows)
        self.w_in = nn.Linear(in_dim, n, bias=True).double()
        self.w_out = nn.Linear(n, out_dim, bias=True).double()
        with torch.no_grad():
            self.w_in.weight.zero_()
            self.w_in.bias.zero_()
            self.w_out.weight.zero_()
            self.w_out.bias.zero_()
            for o_idx, bval in base_out.items():
                self.w_out.bias[o_idx] = bval
            for i, (col, scale, bias, dw) in enumerate(rows):
                self.w_in.weight[i, col] = scale
                self.w_in.bias[i] = bias
                for o_idx, val in dw.items():
                    self.w_out.weight[o_idx, i] = val
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.w_in(x)
        ind = 1.0 - F.relu(1.0 - F.relu(z))
        return self.w_out(ind)


class ReGLULayer(nn.Module):
    """Standard Transformer Gated-MLP layer: W_down @ (ReLU(W_gate @ x + b_g) * (W_up @ x + b_u))."""

    def __init__(self, in_dim: int, hid_dim: int, out_dim: int):
        super().__init__()
        self.w_gate = nn.Linear(in_dim, hid_dim, bias=True)
        self.w_up = nn.Linear(in_dim, hid_dim, bias=True)
        self.w_down = nn.Linear(hid_dim, out_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.relu(self.w_gate(x)) * self.w_up(x))


OP_NOP = 0

OP_PUSH = 1

OP_ADD = 2

OP_SUB = 3

OP_MUL = 4

OP_DIV = 5

OP_SQRT = 6

OP_EXP = 7

OP_LN = 8

OP_SIN = 9

OP_COS = 10

OP_POW = 11

OP_NEG = 12

OP_ABS = 13

OP_DUP = 14

OP_HALT = 15

NUM_OPCODES = 16


class LoopedScientificALU(nn.Module):
    """Compiled 3-Stage Pipelined Looped Gated-MLP Scientific CPU (ReGLU).

    Every single loop tick executes the EXACT same shared weights:
        mid = P1 @ h + stage1(h)          # Stage 1: Stack read + Range-reduction + Pure ReGLU products
        exe = P2 @ mid + stage2(mid)      # Stage 2: Opcode/Micro-tick MUX (Newton/Horner/Arithmetic)
        h   = exe[:H] + stage3(exe)       # Stage 3: Stack writeback + PC/SUB clock shift

    Zero gradient descent. Zero Python math/branching on operand values in forward().
    """

    MAX_STACK = 8
    MAX_PROG = 28
    NUM_SUB = 14
    K_MIN = -10
    K_MAX = 36
    TRIG_K_MIN = -16
    TRIG_K_MAX = 16
    EXP_K_MIN = -29
    EXP_K_MAX = 29
    OFF_STACK = 0
    OFF_SP = 8
    OFF_PC = 17
    OFF_SUB = 45
    OFF_RA = 59
    OFF_RB = 60
    OFF_R0 = 61
    OFF_R1 = 62
    OFF_R2 = 63
    OFF_R3 = 64
    OFF_GATE = 65
    OFF_HALTED = 66
    OFF_CUR_OP = 67
    OFF_CUR_IMM = 83
    H = 84
    BUS_TOP0 = H + 0
    BUS_TOP1 = H + 1
    BUS_RA_ABS = H + 2
    BUS_RB_ABS = H + 3
    BUS_RB_SIGN = H + 4
    BUS_SEED_INV = H + 5
    BUS_SEED_ISQRT = H + 6
    BUS_LN_KLN2 = H + 7
    BUS_LN_INV2K = H + 8
    BUS_EXP_R = H + 9
    BUS_EXP_2K = H + 10
    BUS_TRIG_U = H + 11
    BUS_RA_X_RB = H + 12
    BUS_R0_X_R1 = H + 13
    BUS_R0_X_R2 = H + 14
    BUS_R0_X_R3 = H + 15
    BUS_R1_SQ = H + 16
    BUS_R0_SQ = H + 17
    BUS_RA_X_R0 = H + 18
    BUS_R3_X_R0 = H + 19
    BUS_NEWTON_INV = H + 20
    BUS_R1_X_R3 = H + 21
    BUS_RA_X_INV2K = H + 22
    BUS_RES = H + 23
    BUS_WMODE = H + 24
    BUS_ADV_PC = H + 27
    BUS_ADV_SUB = H + 28
    MID_DIM = H + 29

    def __init__(self):
        super().__init__()
        self.stage1 = self._compile_stage1()
        self.step_bank = self._compile_step_bank()
        self.stage2 = self._compile_stage2()
        self.stage3 = self._compile_stage3()
        self.register_buffer("P1", torch.zeros(self.MID_DIM, self.H, dtype=torch.float64))
        self.P1[: self.H, : self.H] = torch.eye(self.H, dtype=torch.float64)
        for p in self.parameters():
            p.requires_grad_(False)

    def _compile_stage1(self) -> ReGLULayer:
        b = _ReGLUBuilder(self.H, self.MID_DIM)
        for sp in range(1, self.MAX_STACK + 1):
            b.add_gated(
                {self.OFF_SP + sp: 1.0},
                0.0,
                {self.OFF_STACK + sp - 1: 1.0},
                0.0,
                {self.BUS_TOP0: 1.0},
            )
        for sp in range(2, self.MAX_STACK + 1):
            b.add_gated(
                {self.OFF_SP + sp: 1.0},
                0.0,
                {self.OFF_STACK + sp - 2: 1.0},
                0.0,
                {self.BUS_TOP1: 1.0},
            )
        b.add_relu({self.OFF_RA: 1.0}, 0.0, {self.BUS_RA_ABS: 1.0})
        b.add_relu({self.OFF_RA: -1.0}, 0.0, {self.BUS_RA_ABS: 1.0})
        b.add_relu({self.OFF_RB: 1.0}, 0.0, {self.BUS_RB_ABS: 1.0})
        b.add_relu({self.OFF_RB: -1.0}, 0.0, {self.BUS_RB_ABS: 1.0})
        b.add_linear({}, -1.0, {self.BUS_RB_SIGN: 1.0})
        b.add_step_ge({self.OFF_RB: 1.0}, thr=0.0, eps=1e-07, down_w={self.BUS_RB_SIGN: 2.0})

        def add_pow2_bank(reg_idx: int, val_fn, out_idx: int, signed_abs: bool = True):
            ks = list(range(self.K_MIN, self.K_MAX + 1))
            b.add_linear({}, val_fn(ks[0]), {out_idx: 1.0})
            for i in range(1, len(ks)):
                k = ks[i]
                dv = val_fn(k) - val_fn(ks[i - 1])
                thr = float(2.0**k)
                eps = thr * 0.0001
                b.add_step_ge({reg_idx: 1.0}, thr=thr, eps=eps, down_w={out_idx: dv})
                if signed_abs:
                    b.add_step_ge({reg_idx: -1.0}, thr=thr, eps=eps, down_w={out_idx: dv})

        add_pow2_bank(self.OFF_RB, lambda k: 0.75 * 2.0 ** (-k), self.BUS_SEED_INV, signed_abs=True)
        add_pow2_bank(
            self.OFF_RA, lambda k: 0.85 * 2.0 ** (-0.5 * k), self.BUS_SEED_ISQRT, signed_abs=False
        )
        add_pow2_bank(
            self.OFF_RA, lambda k: float(k) * math.log(2.0), self.BUS_LN_KLN2, signed_abs=False
        )
        add_pow2_bank(
            self.OFF_RA, lambda k: float(2.0 ** (-k)), self.BUS_LN_INV2K, signed_abs=False
        )
        ln2 = math.log(2.0)
        b.add_linear({self.OFF_RA: 1.0}, -float(self.EXP_K_MIN) * ln2, {self.BUS_EXP_R: 1.0})
        b.add_linear({}, float(2.0**self.EXP_K_MIN), {self.BUS_EXP_2K: 1.0})
        for k in range(self.EXP_K_MIN + 1, self.EXP_K_MAX + 1):
            thr = (k - 0.5) * ln2
            dv_2k = float(2.0**k) - float(2.0 ** (k - 1))
            b.add_step_ge(
                {self.OFF_RA: 1.0},
                thr=thr,
                eps=0.0001,
                down_w={self.BUS_EXP_R: -ln2, self.BUS_EXP_2K: dv_2k},
            )
        two_pi = 2.0 * math.pi
        b.add_linear({self.OFF_RA: 1.0}, -float(self.TRIG_K_MIN) * two_pi, {self.BUS_TRIG_U: 1.0})
        for k in range(self.TRIG_K_MIN + 1, self.TRIG_K_MAX + 1):
            thr = (k - 0.5) * two_pi
            b.add_step_ge(
                {self.OFF_RA: 1.0}, thr=thr, eps=0.0001, down_w={self.BUS_TRIG_U: -two_pi}
            )
        b.add_product({self.OFF_RA: 1.0}, {self.OFF_RB: 1.0}, {self.BUS_RA_X_RB: 1.0})
        b.add_product({self.OFF_R0: 1.0}, {self.OFF_R1: 1.0}, {self.BUS_R0_X_R1: 1.0})
        b.add_product({self.OFF_R0: 1.0}, {self.OFF_R2: 1.0}, {self.BUS_R0_X_R2: 1.0})
        b.add_product({self.OFF_R0: 1.0}, {self.OFF_R3: 1.0}, {self.BUS_R0_X_R3: 1.0})
        b.add_product({self.OFF_R1: 1.0}, {self.OFF_R1: 1.0}, {self.BUS_R1_SQ: 1.0})
        b.add_product({self.OFF_R0: 1.0}, {self.OFF_R0: 1.0}, {self.BUS_R0_SQ: 1.0})
        b.add_product({self.OFF_RA: 1.0}, {self.OFF_R0: 1.0}, {self.BUS_RA_X_R0: 1.0})
        b.add_product({self.OFF_R1: 1.0}, {self.OFF_R3: 1.0}, {self.BUS_R1_X_R3: 1.0})
        return b.build()

    def _compile_stage2(self) -> ReGLULayer:
        """Stage 2 (MID_DIM -> MID_DIM delta): executes the exact micro-program for every opcode!"""
        b = _ReGLUBuilder(self.MID_DIM, self.MID_DIM)
        op = self.OFF_CUR_OP
        sub = self.OFF_SUB

        def g_op(code: int) -> Tuple[Dict[int, float], float]:
            return ({op + code: 1.0, self.OFF_GATE: 1.0, self.OFF_HALTED: -1.0}, -1.0)

        def g_sub(code: int, s: int) -> Tuple[Dict[int, float], float]:
            return ({op + code: 1.0, sub + s: 1.0, self.OFF_GATE: 1.0, self.OFF_HALTED: -1.0}, -2.0)

        def set_r(gw, gb, reg: int, vw: Dict[int, float], vb: float = 0.0):
            uw = dict(vw)
            uw[reg] = uw.get(reg, 0.0) - 1.0
            b.add_gated(gw, gb, uw, vb, {reg: 1.0})

        def commit(gw, gb, vw: Dict[int, float], wmode: int, vb: float = 0.0):
            b.add_gated(gw, gb, vw, vb, {self.BUS_RES: 1.0})
            b.add_gated(gw, gb, {}, 1.0, {self.BUS_WMODE + wmode: 1.0, self.BUS_ADV_PC: 1.0})

        def step_sub(gw, gb):
            b.add_gated(gw, gb, {}, 1.0, {self.BUS_ADV_SUB: 1.0})

        gw, gb = g_op(OP_HALT)
        b.add_gated(gw, gb, {}, 1.0, {self.OFF_HALTED: 1.0})
        gw, gb = g_op(OP_NOP)
        b.add_gated(gw, gb, {}, 1.0, {self.BUS_ADV_PC: 1.0})
        gw, gb = g_op(OP_PUSH)
        commit(gw, gb, {self.OFF_CUR_IMM: 1.0}, wmode=0)
        gw, gb = g_op(OP_ADD)
        commit(gw, gb, {self.BUS_TOP1: 1.0, self.BUS_TOP0: 1.0}, wmode=2)
        gw, gb = g_op(OP_SUB)
        commit(gw, gb, {self.BUS_TOP1: 1.0, self.BUS_TOP0: -1.0}, wmode=2)
        gw, gb = g_op(OP_NEG)
        commit(gw, gb, {self.BUS_TOP0: -1.0}, wmode=1)
        gw, gb = g_op(OP_DUP)
        commit(gw, gb, {self.BUS_TOP0: 1.0}, wmode=0)
        gw, gb = g_sub(OP_MUL, 0)
        set_r(gw, gb, self.OFF_RA, {self.BUS_TOP1: 1.0})
        set_r(gw, gb, self.OFF_RB, {self.BUS_TOP0: 1.0})
        step_sub(gw, gb)
        gw, gb = g_sub(OP_MUL, 1)
        commit(gw, gb, {self.BUS_RA_X_RB: 1.0}, wmode=2)
        gw, gb = g_sub(OP_ABS, 0)
        set_r(gw, gb, self.OFF_RA, {self.BUS_TOP0: 1.0})
        step_sub(gw, gb)
        gw, gb = g_sub(OP_ABS, 1)
        commit(gw, gb, {self.BUS_RA_ABS: 1.0}, wmode=1)
        gw, gb = g_sub(OP_DIV, 0)
        set_r(gw, gb, self.OFF_RA, {self.BUS_TOP1: 1.0})
        set_r(gw, gb, self.OFF_RB, {self.BUS_TOP0: 1.0})
        step_sub(gw, gb)
        gw, gb = g_sub(OP_DIV, 1)
        set_r(gw, gb, self.OFF_R0, {self.BUS_SEED_INV: 1.0})
        set_r(gw, gb, self.OFF_R1, {self.BUS_RB_ABS: 1.0})
        set_r(gw, gb, self.OFF_R2, {self.BUS_RB_SIGN: 1.0})
        step_sub(gw, gb)
        for it in range(5):
            s_a = 2 + 2 * it
            s_b = 3 + 2 * it
            gw, gb = g_sub(OP_DIV, s_a)
            set_r(gw, gb, self.OFF_R3, {self.BUS_R0_X_R1: -1.0}, vb=2.0)
            step_sub(gw, gb)
            gw, gb = g_sub(OP_DIV, s_b)
            set_r(gw, gb, self.OFF_R0, {self.BUS_R0_X_R3: 1.0})
            step_sub(gw, gb)
        gw, gb = g_sub(OP_DIV, 12)
        set_r(gw, gb, self.OFF_R0, {self.BUS_R0_X_R2: 1.0})
        step_sub(gw, gb)
        gw, gb = g_sub(OP_DIV, 13)
        commit(gw, gb, {self.BUS_RA_X_R0: 1.0}, wmode=2)
        gw, gb = g_sub(OP_SQRT, 0)
        set_r(gw, gb, self.OFF_RA, {self.BUS_TOP0: 1.0})
        step_sub(gw, gb)
        gw, gb = g_sub(OP_SQRT, 1)
        set_r(gw, gb, self.OFF_R0, {self.BUS_SEED_ISQRT: 1.0})
        set_r(gw, gb, self.OFF_R1, {self.OFF_RA: 1.0})
        step_sub(gw, gb)
        for it in range(3):
            s_a = 2 + 3 * it
            s_b = 3 + 3 * it
            s_c = 4 + 3 * it
            gw, gb = g_sub(OP_SQRT, s_a)
            set_r(gw, gb, self.OFF_R3, {self.BUS_R0_SQ: 1.0})
            step_sub(gw, gb)
            gw, gb = g_sub(OP_SQRT, s_b)
            set_r(gw, gb, self.OFF_R3, {self.BUS_R1_X_R3: -0.5}, vb=1.5)
            step_sub(gw, gb)
            gw, gb = g_sub(OP_SQRT, s_c)
            set_r(gw, gb, self.OFF_R0, {self.BUS_R0_X_R3: 1.0})
            step_sub(gw, gb)
        gw, gb = g_sub(OP_SQRT, 11)
        commit(gw, gb, {self.BUS_RA_X_R0: 1.0}, wmode=1)
        gw, gb = g_sub(OP_EXP, 0)
        set_r(gw, gb, self.OFF_RA, {self.BUS_TOP0: 1.0})
        step_sub(gw, gb)
        gw, gb = g_sub(OP_EXP, 1)
        set_r(gw, gb, self.OFF_R1, {self.BUS_EXP_R: 1.0})
        set_r(gw, gb, self.OFF_R2, {self.BUS_EXP_2K: 1.0})
        set_r(gw, gb, self.OFF_R0, {}, vb=1.0 / 720.0)
        step_sub(gw, gb)
        exp_coeffs = [1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 1.0 / 2.0, 1.0, 1.0]
        for i, c in enumerate(exp_coeffs):
            gw, gb = g_sub(OP_EXP, 2 + i)
            set_r(gw, gb, self.OFF_R0, {self.BUS_R0_X_R1: 1.0}, vb=c)
            step_sub(gw, gb)
        gw, gb = g_sub(OP_EXP, 8)
        commit(gw, gb, {self.BUS_R0_X_R2: 1.0}, wmode=1)
        gw, gb = g_sub(OP_LN, 0)
        set_r(gw, gb, self.OFF_RA, {self.BUS_TOP0: 1.0})
        step_sub(gw, gb)
        gw, gb = g_sub(OP_LN, 1)
        set_r(gw, gb, self.OFF_R0, {self.BUS_LN_INV2K: 1.0})
        set_r(gw, gb, self.OFF_R2, {self.BUS_LN_KLN2: 1.0})
        step_sub(gw, gb)
        gw, gb = g_sub(OP_LN, 2)
        set_r(gw, gb, self.OFF_R1, {self.BUS_RA_X_R0: 1.0}, vb=1.0)
        set_r(gw, gb, self.OFF_R3, {self.BUS_RA_X_R0: 1.0}, vb=-1.0)
        set_r(gw, gb, self.OFF_R0, {self.BUS_RA_X_R0: -1.0 / 6.0}, vb=2.0 / 3.0)
        step_sub(gw, gb)
        for it in range(2):
            s_a = 3 + 2 * it
            s_b = 4 + 2 * it
            gw, gb = g_sub(OP_LN, s_a)
            set_r(gw, gb, self.OFF_RA, {self.BUS_R0_X_R1: -1.0}, vb=2.0)
            step_sub(gw, gb)
            gw, gb = g_sub(OP_LN, s_b)
            set_r(gw, gb, self.OFF_R0, {self.BUS_RA_X_R0: 1.0})
            step_sub(gw, gb)
        gw, gb = g_sub(OP_LN, 7)
        set_r(gw, gb, self.OFF_R1, {self.BUS_R0_X_R3: 1.0})
        set_r(gw, gb, self.OFF_RA, {self.BUS_R0_X_R3: 2.0})
        step_sub(gw, gb)
        gw, gb = g_sub(OP_LN, 8)
        set_r(gw, gb, self.OFF_R1, {self.BUS_R1_SQ: 1.0})
        set_r(gw, gb, self.OFF_R0, {}, vb=1.0 / 9.0)
        step_sub(gw, gb)
        for i, c in enumerate([1.0 / 7.0, 1.0 / 5.0, 1.0 / 3.0, 1.0]):
            gw, gb = g_sub(OP_LN, 9 + i)
            set_r(gw, gb, self.OFF_R0, {self.BUS_R0_X_R1: 1.0}, vb=c)
            step_sub(gw, gb)
        gw, gb = g_sub(OP_LN, 13)
        commit(gw, gb, {self.BUS_RA_X_R0: 1.0, self.OFF_R2: 1.0}, wmode=1)
        gw, gb = g_sub(OP_SIN, 0)
        set_r(gw, gb, self.OFF_RA, {self.BUS_TOP0: 1.0})
        step_sub(gw, gb)
        gw, gb = g_sub(OP_SIN, 1)
        set_r(gw, gb, self.OFF_R1, {self.BUS_TRIG_U: 1.0})
        set_r(gw, gb, self.OFF_R2, {self.BUS_TRIG_U: 1.0})
        step_sub(gw, gb)
        sin_coeffs = [1.0 / math.factorial(2 * k + 1) for k in range(8, -1, -1)]
        gw, gb = g_sub(OP_SIN, 2)
        set_r(gw, gb, self.OFF_R1, {self.BUS_R1_SQ: -1.0})
        set_r(gw, gb, self.OFF_R0, {}, vb=sin_coeffs[0])
        step_sub(gw, gb)
        for i, c in enumerate(sin_coeffs[1:]):
            gw, gb = g_sub(OP_SIN, 3 + i)
            set_r(gw, gb, self.OFF_R0, {self.BUS_R0_X_R1: 1.0}, vb=c)
            step_sub(gw, gb)
        gw, gb = g_sub(OP_SIN, 11)
        commit(gw, gb, {self.BUS_R0_X_R2: 1.0}, wmode=1)
        gw, gb = g_sub(OP_COS, 0)
        set_r(gw, gb, self.OFF_RA, {self.BUS_TOP0: 1.0})
        step_sub(gw, gb)
        gw, gb = g_sub(OP_COS, 1)
        set_r(gw, gb, self.OFF_R1, {self.BUS_TRIG_U: 1.0})
        step_sub(gw, gb)
        cos_coeffs = [1.0 / math.factorial(2 * k) for k in range(9, -1, -1)]
        gw, gb = g_sub(OP_COS, 2)
        set_r(gw, gb, self.OFF_R1, {self.BUS_R1_SQ: -1.0})
        set_r(gw, gb, self.OFF_R0, {}, vb=cos_coeffs[0])
        step_sub(gw, gb)
        for i, c in enumerate(cos_coeffs[1:]):
            gw, gb = g_sub(OP_COS, 3 + i)
            set_r(gw, gb, self.OFF_R0, {self.BUS_R0_X_R1: 1.0}, vb=c)
            step_sub(gw, gb)
        gw, gb = g_sub(OP_COS, 12)
        commit(gw, gb, {self.OFF_R0: 1.0}, wmode=1)
        return b.build()

    def _compile_stage3(self) -> ReGLULayer:
        """Stage 3 (MID_DIM -> H delta): applies stack writeback at SP, updates SP, advances PC or SUB."""
        b = _ReGLUBuilder(self.MID_DIM, self.H)
        wm_push = self.BUS_WMODE + 0
        wm_repl = self.BUS_WMODE + 1
        wm_popr = self.BUS_WMODE + 2
        for sp in range(self.MAX_STACK):
            gw = {self.OFF_SP + sp: 1.0, wm_push: 1.0}
            b.add_gated(
                gw,
                -1.0,
                {self.BUS_RES: 1.0, self.OFF_STACK + sp: -1.0},
                0.0,
                {self.OFF_STACK + sp: 1.0},
            )
            b.add_gated(gw, -1.0, {}, 1.0, {self.OFF_SP + sp: -1.0, self.OFF_SP + sp + 1: 1.0})
        for sp in range(1, self.MAX_STACK + 1):
            gw = {self.OFF_SP + sp: 1.0, wm_repl: 1.0}
            b.add_gated(
                gw,
                -1.0,
                {self.BUS_RES: 1.0, self.OFF_STACK + sp - 1: -1.0},
                0.0,
                {self.OFF_STACK + sp - 1: 1.0},
            )
        for sp in range(2, self.MAX_STACK + 1):
            gw = {self.OFF_SP + sp: 1.0, wm_popr: 1.0}
            b.add_gated(
                gw,
                -1.0,
                {self.BUS_RES: 1.0, self.OFF_STACK + sp - 2: -1.0},
                0.0,
                {self.OFF_STACK + sp - 2: 1.0},
            )
            b.add_gated(gw, -1.0, {}, 1.0, {self.OFF_SP + sp: -1.0, self.OFF_SP + sp - 1: 1.0})
        for pc in range(self.MAX_PROG - 1):
            b.add_gated(
                {self.OFF_PC + pc: 1.0, self.BUS_ADV_PC: 1.0},
                -1.0,
                {},
                1.0,
                {self.OFF_PC + pc: -1.0, self.OFF_PC + pc + 1: 1.0},
            )
        for s in range(1, self.NUM_SUB):
            b.add_gated(
                {self.OFF_SUB + s: 1.0, self.BUS_ADV_PC: 1.0},
                -1.0,
                {},
                1.0,
                {self.OFF_SUB + s: -1.0, self.OFF_SUB + 0: 1.0},
            )
        for s in range(self.NUM_SUB - 1):
            b.add_gated(
                {self.OFF_SUB + s: 1.0, self.BUS_ADV_SUB: 1.0},
                -1.0,
                {},
                1.0,
                {self.OFF_SUB + s: -1.0, self.OFF_SUB + s + 1: 1.0},
            )
        return b.build()

    def _upgrade_sqrt_half_octave_seed(self):
        """Upgrade BUS_SEED_ISQRT in Stage 1 to half-octave buckets (step = sqrt(2))
        so max initial error |1 - x*u0^2| <= 0.18 -> 3 Newton iters hit < 2e-7 exact float32!
        """
        pass

    def loop_step(
        self, h: torch.Tensor, prog_ops: torch.Tensor, prog_imm: torch.Tensor
    ) -> torch.Tensor:
        """One shared looped clock cycle:
        0. Attention fetch: cur_op = PC @ prog_ops, cur_imm = PC @ prog_imm
        1. Stage 1 (ReGLU): stack read, range reduction, exact bilinear products
        2. Stage 2 (ReGLU): opcode/micro-tick ALU execution
        3. Stage 3 (ReGLU): stack writeback & PC/SUB update
        """
        pc = h[..., self.OFF_PC : self.OFF_PC + self.MAX_PROG]
        cur_op = torch.einsum("bp,bpo->bo", pc, prog_ops)
        cur_imm = torch.einsum("bp,bp->b", pc, prog_imm).unsqueeze(-1)
        h_in = h.clone()
        h_in[..., self.OFF_CUR_OP : self.OFF_CUR_OP + NUM_OPCODES] = cur_op
        h_in[..., self.OFF_CUR_IMM : self.OFF_CUR_IMM + 1] = cur_imm
        mid = F.linear(h_in, self.P1) + self.stage1(h_in) + self.step_bank(h_in)
        exe = mid + self.stage2(mid)
        h_next = exe[..., : self.H] + self.stage3(exe)
        return h_next

    def forward(
        self,
        prog_ops: torch.Tensor,
        prog_imm: torch.Tensor,
        active_gate: Optional[torch.Tensor] = None,
        max_loops: int = 80,
    ) -> torch.Tensor:
        """Runs the shared looped weights for `max_loops` iterations across batch B.
        Returns the final top-of-stack scalar `h[:, OFF_STACK]` (exact 0.0 when dormant).
        """
        B = prog_ops.shape[0]
        dev = prog_ops.device
        p_ops = prog_ops.to(dtype=torch.float64)
        p_imm = prog_imm.to(dtype=torch.float64)
        h = torch.zeros(B, self.H, dtype=torch.float64, device=dev)
        if active_gate is None:
            h[:, self.OFF_GATE] = 1.0
        else:
            h[:, self.OFF_GATE] = active_gate.to(dev, dtype=torch.float64)
        h[:, self.OFF_SP + 0] = 1.0
        h[:, self.OFF_PC + 0] = 1.0
        h[:, self.OFF_SUB + 0] = 1.0
        for step_i in range(max_loops):
            h = self.loop_step(h, p_ops, p_imm)
            if step_i & 3 == 3 and bool((h[:, self.OFF_HALTED] > 0.5).all().item()):
                break
        return h[:, self.OFF_STACK + 0].float()


def _patch_half_octave_sqrt():

    def _s1_no_pow2(self: LoopedScientificALU) -> ReGLULayer:
        b = _ReGLUBuilder(self.H, self.MID_DIM)
        for sp in range(1, self.MAX_STACK + 1):
            b.add_gated(
                {self.OFF_SP + sp: 1.0},
                0.0,
                {self.OFF_STACK + sp - 1: 1.0},
                0.0,
                {self.BUS_TOP0: 1.0},
            )
        for sp in range(2, self.MAX_STACK + 1):
            b.add_gated(
                {self.OFF_SP + sp: 1.0},
                0.0,
                {self.OFF_STACK + sp - 2: 1.0},
                0.0,
                {self.BUS_TOP1: 1.0},
            )
        b.add_relu({self.OFF_RA: 1.0}, 0.0, {self.BUS_RA_ABS: 1.0})
        b.add_relu({self.OFF_RA: -1.0}, 0.0, {self.BUS_RA_ABS: 1.0})
        b.add_relu({self.OFF_RB: 1.0}, 0.0, {self.BUS_RB_ABS: 1.0})
        b.add_relu({self.OFF_RB: -1.0}, 0.0, {self.BUS_RB_ABS: 1.0})
        ln2 = math.log(2.0)
        b.add_linear({self.OFF_RA: 1.0}, -float(self.EXP_K_MIN) * ln2, {self.BUS_EXP_R: 1.0})
        two_pi = 2.0 * math.pi
        b.add_linear({self.OFF_RA: 1.0}, -float(self.TRIG_K_MIN) * two_pi, {self.BUS_TRIG_U: 1.0})
        b.add_product({self.OFF_RA: 1.0}, {self.OFF_RB: 1.0}, {self.BUS_RA_X_RB: 1.0})
        b.add_product({self.OFF_R0: 1.0}, {self.OFF_R1: 1.0}, {self.BUS_R0_X_R1: 1.0})
        b.add_product({self.OFF_R0: 1.0}, {self.OFF_R2: 1.0}, {self.BUS_R0_X_R2: 1.0})
        b.add_product({self.OFF_R0: 1.0}, {self.OFF_R3: 1.0}, {self.BUS_R0_X_R3: 1.0})
        b.add_product({self.OFF_R1: 1.0}, {self.OFF_R1: 1.0}, {self.BUS_R1_SQ: 1.0})
        b.add_product({self.OFF_R0: 1.0}, {self.OFF_R0: 1.0}, {self.BUS_R0_SQ: 1.0})
        b.add_product({self.OFF_RA: 1.0}, {self.OFF_R0: 1.0}, {self.BUS_RA_X_R0: 1.0})
        b.add_product({self.OFF_R1: 1.0}, {self.OFF_R3: 1.0}, {self.BUS_R1_X_R3: 1.0})
        return b.build()

    def _compile_step_bank(self: LoopedScientificALU) -> ExactStepBank:
        """Zero-cancellation pure-ReLU nested-clamp step bank (1 - ReLU(1 - ReLU(z))):
        handles power-of-2 buckets across [2^-16, 2^40] (1e-5 to 1e12), sign(RB), exp, and trig!
        """
        rows: List[Tuple[int, float, float, Dict[int, float]]] = []
        base_out: Dict[int, float] = {}

        def add_step(col: int, sign_x: float, thr: float, eps: float, dw: Dict[int, float]):
            inv_e = 1.0 / eps
            rows.append((col, sign_x * inv_e, -(thr - eps) * inv_e, dw))

        base_out[self.BUS_RB_SIGN] = -1.0
        add_step(self.OFF_RB, 1.0, 0.0, 1e-12, {self.BUS_RB_SIGN: 2.0})

        def add_bank(col: int, exps: List[float], val_fn, out_idx: int, signed_abs: bool = True):
            base_out[out_idx] = base_out.get(out_idx, 0.0) + val_fn(exps[0])
            for i in range(1, len(exps)):
                e = exps[i]
                dv = val_fn(e) - val_fn(exps[i - 1])
                thr = float(2.0**e)
                eps = thr * 0.0001
                add_step(col, 1.0, thr, eps, {out_idx: dv})
                if signed_abs:
                    add_step(col, -1.0, thr, eps, {out_idx: dv})

        int_exps = [float(k) for k in range(-16, 41)]
        half_exps = [0.5 * k for k in range(-32, 81)]
        add_bank(
            self.OFF_RB, int_exps, lambda k: 0.75 * 2.0 ** (-k), self.BUS_SEED_INV, signed_abs=True
        )
        add_bank(
            self.OFF_RA,
            half_exps,
            lambda e: float(2.0 ** (-0.5 * e - 0.125)),
            self.BUS_SEED_ISQRT,
            signed_abs=False,
        )
        add_bank(
            self.OFF_RA,
            int_exps,
            lambda k: float(k) * math.log(2.0),
            self.BUS_LN_KLN2,
            signed_abs=False,
        )
        add_bank(
            self.OFF_RA, int_exps, lambda k: float(2.0 ** (-k)), self.BUS_LN_INV2K, signed_abs=False
        )
        ln2 = math.log(2.0)
        base_out[self.BUS_EXP_2K] = float(2.0**self.EXP_K_MIN)
        for k in range(self.EXP_K_MIN + 1, self.EXP_K_MAX + 1):
            thr = (k - 0.5) * ln2
            dv_2k = float(2.0**k) - float(2.0 ** (k - 1))
            add_step(self.OFF_RA, 1.0, thr, 1e-05, {self.BUS_EXP_R: -ln2, self.BUS_EXP_2K: dv_2k})
        two_pi = 2.0 * math.pi
        for k in range(self.TRIG_K_MIN + 1, self.TRIG_K_MAX + 1):
            thr = (k - 0.5) * two_pi
            add_step(self.OFF_RA, 1.0, thr, 1e-05, {self.BUS_TRIG_U: -two_pi})
        return ExactStepBank(self.H, self.MID_DIM, rows, base_out)

    LoopedScientificALU._compile_stage1 = _s1_no_pow2
    LoopedScientificALU._compile_step_bank = _compile_step_bank


_patch_half_octave_sqrt()

from workshop_core.arithmetic import compile_rpn, validate_rpn, check_observations


def compile_expr_to_rpn(expr: str) -> List[Tuple[str, Optional[float]]]:
    """Parse infix notation using the instruction and stack limits of this ALU."""
    return compile_rpn(expr,max_ops=LoopedScientificALU.MAX_PROG-1,max_stack=LoopedScientificALU.MAX_STACK)


@torch.no_grad()
def checked_value(alu, expression):
    """Run the actual neural tape and reject undefined or inaccurate scalar predictions."""
    code=compile_expr_to_rpn(expression)
    if any(tag=="PUSH_X"for tag,_ in code):
        raise ValueError("Variable x requires a curve input")
    ops,imm,steps=encode_rpn_batch(code,[0.],next(alu.parameters()).device)
    value=float(alu(ops,imm,max_loops=steps)[0].item())
    if not check_observations(code,[0.],[value])[0]:
        raise ValueError("ALU result outside its domain or measurement tolerance")
    return value


def encode_rpn_batch(
    rpn: Sequence[Tuple[str, Optional[float]]],
    x_values: Optional[Sequence[float]] = None,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Encode an RPN program into batched neural tape tensors `(prog_ops [B, P, 16], prog_imm [B, P])`.
    Returns `(prog_ops, prog_imm, recommended_loops)`.
    """
    xs = [0.0] if x_values is None else list(x_values)
    validate_rpn(rpn,max_ops=LoopedScientificALU.MAX_PROG-1,max_stack=LoopedScientificALU.MAX_STACK)
    if not xs or not np.isfinite(np.array(xs,dtype=np.float32)).all():
        raise ValueError("Use a nonempty finite batch")
    B = len(xs)
    P = LoopedScientificALU.MAX_PROG
    if len(rpn) + 1 > P:
        raise ValueError(f"Expression exceeds MAX_PROG={P} instructions ({len(rpn)} ops)")
    tag_to_op = {
        "PUSH": OP_PUSH,
        "PUSH_X": OP_PUSH,
        "DUP": OP_DUP,
        "+": OP_ADD,
        "-": OP_SUB,
        "*": OP_MUL,
        "/": OP_DIV,
        "sqrt": OP_SQRT,
        "exp": OP_EXP,
        "ln": OP_LN,
        "log": OP_LN,
        "sin": OP_SIN,
        "cos": OP_COS,
        "u-": OP_NEG,
        "abs": OP_ABS,
    }
    ticks_by_op = {
        OP_PUSH: 1,
        OP_DUP: 1,
        OP_ADD: 1,
        OP_SUB: 1,
        OP_NEG: 1,
        OP_HALT: 1,
        OP_MUL: 2,
        OP_ABS: 2,
        OP_EXP: 9,
        OP_SQRT: 12,
        OP_SIN: 12,
        OP_COS: 13,
        OP_DIV: 14,
        OP_LN: 14,
    }
    prog_ops = torch.zeros(B, P, NUM_OPCODES, dtype=torch.float32, device=device)
    prog_imm = torch.zeros(B, P, dtype=torch.float32, device=device)
    x_tensor = torch.tensor(xs, dtype=torch.float32, device=device)
    total_ticks = 2
    for pc, (tag, imm) in enumerate(rpn):
        code = tag_to_op[tag]
        prog_ops[:, pc, code] = 1.0
        total_ticks += ticks_by_op.get(code, 14)
        if tag == "PUSH":
            prog_imm[:, pc] = float(imm)
        elif tag == "PUSH_X":
            prog_imm[:, pc] = x_tensor
    prog_ops[:, len(rpn), OP_HALT] = 1.0
    return (prog_ops, prog_imm, total_ticks)


class LoopedGraphingEngine:
    """Graph verified predictions of a neural ALU with finite differences and Simpson integration.

    Invalid samples are marked as NaN. Root detection finds sample zeros and
    verified sign changes only. Finite sampling can miss tangencies and features.
    """

    def __init__(
        self, alu: Optional[LoopedScientificALU] = None, device: Optional[torch.device] = None
    ):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.alu = (alu if alu is not None else LoopedScientificALU()).to(self.device)

    @torch.no_grad()
    def eval_expr(self, expr: str) -> float:
        return checked_value(self.alu,expr)

    @torch.no_grad()
    def eval_curve(
        self, expr: str, x_min: float, x_max: float, n_points: int = 201
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        rpn = compile_expr_to_rpn(expr)
        if not math.isfinite(x_min) or not math.isfinite(x_max) or not x_min<x_max or type(n_points)is not int or not 2<=n_points<=65537:
            raise ValueError("Select an increasing finite interval and 2 to 65537 samples")
        xs = np.linspace(x_min, x_max, n_points, dtype=np.float32)
        if not (np.diff(xs)>0).all():
            raise ValueError("The sampling interval exceeds the ALU resolution")
        ops, imm, loops = encode_rpn_batch(rpn, x_values=xs.tolist(), device=self.device)
        t0 = time.time()
        ys = self.alu(ops, imm, max_loops=loops).cpu().numpy()
        ms = (time.time() - t0) * 1000.0
        ys=np.where(check_observations(rpn,xs,ys),ys,np.nan)
        return (xs, ys, ms)

    @torch.no_grad()
    def analyze_function(self, expr: str, x_min: float, x_max: float, n_points: int = 201) -> Dict:
        rpn = compile_expr_to_rpn(expr)
        if type(n_points)is not int or n_points<3 or n_points%2!=1:
            raise ValueError("Use an odd number of points for Simpson integration")
        xs, ys, eval_ms = self.eval_curve(expr, x_min, x_max, n_points)
        eps = (x_max - x_min) * 0.001
        ops_p, imm_p, loops = encode_rpn_batch(
            rpn, x_values=(xs + eps).tolist(), device=self.device
        )
        ops_m, imm_m, _ = encode_rpn_batch(rpn, x_values=(xs - eps).tolist(), device=self.device)
        yp = self.alu(ops_p, imm_p, max_loops=loops).cpu().numpy()
        ym = self.alu(ops_m, imm_m, max_loops=loops).cpu().numpy()
        if not np.isfinite(ys).any():
            raise ValueError("No verified function samples")
        valid=check_observations(rpn,xs+eps,yp)&check_observations(rpn,xs-eps,ym)&np.isfinite(ys)
        dy=np.where(valid,(yp-ym)/(2.*eps),np.nan)
        h = (x_max - x_min) / (n_points - 1)
        weights = np.ones(n_points)
        weights[1:-1:2] = 4.0
        weights[2:-2:2] = 2.0
        integral = float(np.sum(weights * ys) * h / 3.0)
        brackets = []
        for i in range(n_points - 1):
            if np.isfinite(ys[i]) and np.isfinite(ys[i + 1]):
                if ys[i] == 0.0:
                    brackets.append((float(xs[i]), float(xs[i])))
                elif ys[i] * ys[i + 1] < 0.0:
                    brackets.append((float(xs[i]), float(xs[i + 1])))
        if ys[-1]==0.:
            brackets.append((float(xs[-1]),float(xs[-1])))
        roots: List[float] = []
        if brackets:
            lo = np.array([a for a, _ in brackets], dtype=np.float64)
            hi = np.array([b for _, b in brackets], dtype=np.float64)
            ops_lo, imm_lo, _ = encode_rpn_batch(rpn, x_values=lo.tolist(), device=self.device)
            ylo = self.alu(ops_lo, imm_lo, max_loops=loops).cpu().numpy()
            for _ in range(16):
                mid = 0.5 * (lo + hi)
                ops_mid, imm_mid, _ = encode_rpn_batch(
                    rpn, x_values=mid.tolist(), device=self.device
                )
                ymid = self.alu(ops_mid, imm_mid, max_loops=loops).cpu().numpy()
                same = ylo * ymid > 0
                lo = np.where(same, mid, lo)
                ylo = np.where(same, ymid, ylo)
                hi = np.where(same, hi, mid)
            center=.5*(lo+hi)
            ops_end,imm_end,_=encode_rpn_batch(rpn,center.tolist(),device=self.device)
            residual=self.alu(ops_end,imm_end,max_loops=loops).cpu().numpy()
            valid=check_observations(rpn,center,residual)&(np.abs(residual)<1e-4)
            roots=sorted({round(float(value),6)for value in center[valid]})
        extrema: List[Tuple[str, float, float]] = []
        for i in range(1, n_points - 2):
            if dy[i] > 0 and dy[i + 1] <= 0:
                extrema.append(("max", round(float(xs[i]), 3), round(float(ys[i]), 4)))
            elif dy[i] < 0 and dy[i + 1] >= 0:
                extrema.append(("min", round(float(xs[i]), 3), round(float(ys[i]), 4)))
        return {
            "expr": expr,
            "domain": (x_min, x_max),
            "xs": xs,
            "ys": ys,
            "dy": dy,
            "eval_ms": eval_ms,
            "integral": integral,
            "roots": roots,
            "extrema": extrema[:6],
            "y_min": float(np.nanmin(ys)),
            "y_max": float(np.nanmax(ys)),
        }

    @staticmethod
    def render_ascii_plot(info: Dict, width: int = 58, height: int = 14) -> str:
        """Crisp Unicode terminal plot (directly embeddable inside LLM / Inkling 2 responses!)."""
        xs, ys = (info["xs"], info["ys"])
        x_min, x_max = info["domain"]
        y_lo, y_hi = (info["y_min"], info["y_max"])
        if abs(y_hi - y_lo) < 1e-06:
            y_lo -= 1.0
            y_hi += 1.0
        grid = [[" " for _ in range(width)] for _ in range(height)]
        if y_lo <= 0.0 <= y_hi:
            r0 = int(round((y_hi - 0.0) / (y_hi - y_lo) * (height - 1)))
            for c in range(width):
                grid[r0][c] = "─"
        if x_min <= 0.0 <= x_max:
            c0 = int(round((0.0 - x_min) / (x_max - x_min) * (width - 1)))
            for r in range(height):
                grid[r][c0] = "┼" if grid[r][c0] == "─" else "│"
        for x, y in zip(xs, ys):
            if not np.isfinite(y):
                continue
            c = int(round((x - x_min) / (x_max - x_min) * (width - 1)))
            r = int(round((y_hi - y) / (y_hi - y_lo) * (height - 1)))
            c = max(0, min(width - 1, c))
            r = max(0, min(height - 1, r))
            grid[r][c] = "●"
        lines = [
            f"  y = {info['expr']}   (x in [{x_min}, {x_max}], looped-weight eval: {info['eval_ms']:.1f} ms)"
        ]
        for r, row in enumerate(grid):
            label = f"{y_hi:7.2f}" if r == 0 else f"{y_lo:7.2f}" if r == height - 1 else "       "
            lines.append(f"  {label} │{''.join(row)}")
        lines.append(f"          └{'─' * width}")
        lines.append(f"           {x_min:<10.2f}{' ' * (width - 20)}{x_max:>10.2f}")
        lines.append(
            f"  Integral={info['integral']:.5f} | Roots={info['roots']} | Extrema={info['extrema'][:3]}"
        )
        return "\n".join(lines)

    @staticmethod
    def save_png_plot(infos: Sequence[Dict], out_png: str) -> bool:
        """Draw observed curves and their derivatives to a new PNG. Discontinuities leave gaps."""
        try:
            from PIL import Image,ImageDraw,ImageFont
        except ImportError:
            return False
        from .wsp_factors import new_file
        if not 1<=len(infos)<=16:
            raise ValueError("Select between 1 and 16 plots")
        columns=min(len(infos),2)
        W,H=720,494
        image=Image.new("RGB",(W*columns,H*((len(infos)+columns-1)//columns)),"#0c1621")
        draw=ImageDraw.Draw(image)

        def label(x,y,msg,fill="#acbac7",size=16,anchor="la"):
            try:
                font=ImageFont.load_default(size=size)
            except TypeError:
                font=ImageFont.load_default()
            draw.text((x,y),str(msg),fill=fill,font=font,anchor=anchor)

        for i,info in enumerate(infos):
            ox,oy=(i%columns)*W,(i//columns)*H
            l,t,r,b=ox+100,oy+96,ox+660,oy+400
            x,y,d=(np.asarray(info[k],dtype=float) for k in ("xs","ys","dy"))
            if x.ndim!=1 or len(x)<2 or y.shape!=x.shape or d.shape!=x.shape or not np.isfinite(x).all()or not (np.diff(x)>0).all():
                raise ValueError("Use increasing x coordinates and equal size curves")
            finite=np.r_[y[np.isfinite(y)],d[np.isfinite(d)]]
            if not len(finite):
                raise ValueError("No finite predictions to draw")
            lo,hi=min(finite.min(),0.),max(finite.max(),0.)
            pad=(hi-lo)*.05 if hi>lo else .5
            lo,hi=lo-pad,hi+pad

            def X(u):
                return float(l+(r-l)*(u-x[0])/(x[-1]-x[0]))

            def Y(v):
                return float(b-(b-t)*(v-lo)/(hi-lo))

            draw.rounded_rectangle((ox+12,oy+12,ox+W-12,oy+H-12),18,fill="#132434")
            title=str(info['expr'])
            label(ox+38,oy+27,"y = "+title[:48]+("..."if len(title)>48 else ""),"#f7faff",22)
            for offset,color,name in [(0,"#3de3b4","ALU output"),(158,"#97b7ff","Derivative"),(310,"#ffc670","Roots")]:
                draw.line((ox+40+offset,oy+69,ox+63+offset,oy+69),color,4)
                label(ox+72+offset,oy+61,name)
            for tick in np.linspace(0,1,5):
                u=float(x[0]+(x[-1]-x[0])*tick)
                v=float(lo+(hi-lo)*tick)
                draw.line((l,Y(v),r,Y(v)),"#21394c")
                draw.line((X(u),t,X(u),b),"#21394c")
                label(l-9,Y(v),format(v,".3g"),anchor="rm",size=14)
                label(X(u),b+15,format(u,".3g"),anchor="mm",size=14)
            draw.line((l,Y(0),r,Y(0)),"#647c91",2)
            if x[0]<=0<=x[-1]:
                draw.line((X(0),t,X(0),b),"#647c91",2)
            for vals,color,width in ((d,"#97b7ff",2),(y,"#3de3b4",3)):
                prior=None
                for u,v in zip(x,vals):
                    point=(X(u),Y(v)) if np.isfinite(v) else None
                    if prior and point:
                        draw.line((prior,point),color,width)
                    prior=point
            for u in info["roots"]:
                if x[0]<=u<=x[-1]:
                    draw.ellipse((X(u)-4,Y(0)-4,X(u)+4,Y(0)+4),"#ffc670")
            value=info["integral"]
            area=f"{value:.6g}" if np.isfinite(value)else "undefined"
            label(ox+40,oy+441,"Area integral   "+area+"       Roots   "+str(len(info["roots"]))+
                  "       Unverified samples   "+str(np.count_nonzero(~np.isfinite(y))))
        with new_file(out_png)as tmp:
            image.save(tmp,format="PNG")
        return True


class ScientificLoopBridge(nn.Module):
    """An optional logit-bias experiment for a supplied tokenizer and arithmetic circuit.

    One expression per line ending in '= '. Only a consistent numeric prefix is
    continued. Each batch row must pass the domain, accuracy, vocabulary and
    decode checks. Other rows retain an exact zero bias. This live bias is not
    a permanent checkpoint edit. To export a neural graph use workshop_core.freeze.
    """
    MATH_SUFFIX_RE=re.compile(
        r"(?:^|[?:;])\s*(?:(?:what is|solve|compute|calculate)\s+)?([^=\r\n]+?)\s*=\s*(-?[\d.]*[eE]?[+\-]?\d*)$",
        re.IGNORECASE,
    )

    def __init__(self,tokenizer,alu:Optional[LoopedScientificALU]=None,*,strength=100.):
        super().__init__()
        self.tokenizer=tokenizer
        self.alu=alu if alu is not None else LoopedScientificALU()
        self.strength=float(strength)
        if not 0<self.strength<=1e4:
            raise ValueError("Choose a positive finite bias up to 10000")

    def _predict(self,ids,vocab_size):
        text=self.tokenizer.decode(ids,skip_special_tokens=True)
        line=text.rsplit("\n",1)[-1]
        if len(line)>256 or "=" not in line or not line:
            return
        match=self.MATH_SUFFIX_RE.search(line)
        if not match:
            return
        expr,emitted=match.group(1).strip(),match.group(2)
        if not re.search(r"[+\-*/^×÷]|\b(?:sqrt|sin|cos|tan|exp|ln|log|abs)\b",expr,re.I):
            return
        try:
            val=checked_value(self.alu,expr)
        except (ValueError,ArithmeticError):
            return
        if abs(val-round(val))<1e-5 and abs(val)<1e7:
            answer=str(round(val))
        else:
            answer=format(val,".6g")
        if not answer.startswith(emitted):
            return
        remaining=answer[len(emitted):]or "\n"
        next_tokens=self.tokenizer.encode(remaining,add_special_tokens=False)
        if not len(next_tokens):
            return
        token=int(next_tokens[0])
        if not 0<=token<vocab_size:
            return
        new=self.tokenizer.decode(ids+[token],skip_special_tokens=True)
        if len(new)>len(text) and (text+remaining).startswith(new):
            return token

    @torch.no_grad()
    def compute_logit_delta(self,input_ids:torch.Tensor,vocab_size:int,dtype:torch.dtype)->torch.Tensor:
        """Return one bias vector per example. Real model logits are never modified in place."""
        if input_ids.ndim!=2 or input_ids.dtype not in (torch.int64,torch.int32)or not dtype.is_floating_point or type(vocab_size)is not int or vocab_size<=0:
            raise ValueError("Pass a batch of integer token IDs, a vocabulary size and a floating dtype")
        delta=torch.zeros(input_ids.size(0),vocab_size,device=input_ids.device,dtype=dtype)
        for row,ids in enumerate(input_ids.detach().cpu().tolist()):
            token=self._predict(ids,vocab_size)
            if token is not None:
                delta[row,token]=self.strength
        return delta
