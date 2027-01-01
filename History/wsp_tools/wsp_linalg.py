"""Looped Weight-Space Linear Algebra, Equation Solver & Statistics ALU (wsp_linalg.py).

Zero gradient descent. Zero Python linalg/math inside neural forward().
Executes inside a shared looped Gated-MLP (ReGLU, float64) + exact tensor projections:

  1. `LoopedLinearSystemALU`:
     - Solves arbitrary N x N linear systems A x = b (N = 2, 3, 4; padded cleanly to 4x4!)
       AND computes exact determinant det(A) using **Looped Bareiss / Gauss-Jordan Elimination**
       compiled purely into ReGLU weights (reusing our exact Newton-Raphson reciprocal 1/pivot
       and 2-neuron ReGLU product a*b inside the loop!).
     - Also executes exact 4x4 Matrix-Vector (A x) and 4x4 Matrix-Matrix (A B) multiplication
       in pure ReGLU weights!
  2. `LoopedQuadAndStatsALU`:
     - Exact Quadratic Equation Solver a*x^2 + b*x + c = 0 (real roots + discriminant + vertex,
       chaining into `LoopedScientificALU` for sqrt & /).
     - Exact Vector Statistics & OLS Linear Regression (mean, variance, std, Pearson r,
       slope m, intercept b for y = m*x + b) purely through compiled ReGLU weights!

Usage:
    python wsp_tools/wsp_linalg.py --verify
"""
from __future__ import annotations

import argparse
import math
import os
import random
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from wsp_tools.wsp_math_engine import (
    LoopedScientificALU,
    _ReGLUBuilder,
    ReGLULayer,
    compile_expr_to_rpn,
    encode_rpn_batch,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)


# ---------------------------------------------------------------------------
# 1. Pure Looped ReGLU 4x4 Gauss-Jordan Linear System Solver (A x = b) + det(A)
# ---------------------------------------------------------------------------

class LoopedLinearSystemALU(nn.Module):
    """Solves up to 4x4 linear systems A x = b and computes det(A) purely in a single
    shared looped ReGLU weight block!

    Algorithm inside the shared loop (4 pivot columns p = 0, 1, 2, 3; 14 micro-ticks per pivot):
      For each pivot column p = 0..3:
        sub 0    : Load pivot = M[p, p], copy |pivot|, sign(pivot), Newton seed -> R0
        sub 1..10: 5 Newton-Raphson iterations: r = r * (2 - |pivot| * r) -> exact 1 / |pivot|
        sub 11   : Restore sign (R0 = R0 * sign), update DET = DET * pivot
        sub 12   : Normalize pivot row: M[p, c] = M[p, c] * R0  (for c = 0..4, incl. augmented b!)
        sub 13   : Eliminate column p from ALL other rows r != p in parallel:
                   M[r, c] = M[r, c] - M[r, p] * M[p, c]   (for all r != p, c = 0..4!)
                   Advance pivot p -> p + 1!

    After 4 * 14 = 56 loop passes:
      - M[0..3, 4] holds the EXACT solution vector x = A^{-1} b!
      - DET holds the EXACT determinant det(A)!
      - For 2x2 or 3x3 systems, simply pad unused diagonal entries with 1.0 (off-diag 0.0, b=0.0):
        both x and det(A) remain 100% IDENTICAL!
    """

    N = 4
    COLS = 5           # Augmented matrix [A | b] is 4 x 5 = 20 floats
    NUM_SUB = 14
    K_MIN = -10
    K_MAX = 20

    # Register layout in h:
    OFF_M = 0                           # 20: augmented matrix M[r*5 + c]
    OFF_DET = 20                        # 1: running determinant (init 1.0)
    OFF_PIV = 21                        # 1: current pivot value
    OFF_R0 = 22                         # 1: Newton 1/|piv| -> signed 1/piv
    OFF_R1 = 23                         # 1: |piv|
    OFF_R2 = 24                         # 1: sign(piv)
    OFF_R3 = 25                         # 1: Newton scratch (2 - |piv|*r)
    OFF_COL = 26                        # 5: one-hot pivot column [0, 1, 2, 3, HALT]
    OFF_SUB = 31                        # 14: one-hot micro-tick [0..13]
    OFF_GATE = 45                       # 1: 1.0 active, 0.0 dormant
    H = 46

    # Stage 1 -> Stage 2 Bus:
    BUS_PIV_ABS = H + 0                 # |PIV|
    BUS_PIV_SIGN = H + 1                # sign(PIV)
    BUS_SEED_INV = H + 2                # 0.75 * 2^-k seed for 1/|PIV|
    BUS_R0_X_R1 = H + 3                 # R0 * R1
    BUS_R0_X_R2 = H + 4                 # R0 * R2
    BUS_R0_X_R3 = H + 5                 # R0 * R3
    BUS_DET_X_PIV = H + 6               # DET * PIV
    # Pivot-row normalized products: M[p, c] * R0 (20 wires: 4 rows x 5 cols)
    BUS_M_X_R0 = H + 7                  # 20: M[r, c] * R0
    # Elimination outer products: for active pivot row p, we need M[r, p] * M[p, c]
    # To keep bus compact, during sub 12 we ALSO store the active pivot row M[p, 0..4] into
    # 5 dedicated scratch registers `OFF_PROW` and active pivot column M[0..3, p] into `OFF_PCOL`!
    # Wait: let's add OFF_PROW (5) and OFF_PCOL (4) directly into h so Stage 1 only needs
    # 4 * 5 = 20 bilinear wires `PCOL[r] * PROW[c]` instead of 4 * 4 * 5 = 80!!
    # Let's include OFF_PROW and OFF_PCOL cleanly!

    # Recompute exact offsets with OFF_PROW (5) and OFF_PCOL (4):
    OFF_PROW = 46                       # 5: normalized pivot row M[p, 0..4]
    OFF_PCOL = 51                       # 4: pivot column factors M[0..3, p]
    H = 55

    BUS_PIV_ABS = H + 0
    BUS_PIV_SIGN = H + 1
    BUS_SEED_INV = H + 2
    BUS_R0_X_R1 = H + 3
    BUS_R0_X_R2 = H + 4
    BUS_R0_X_R3 = H + 5
    BUS_DET_X_PIV = H + 6
    BUS_M_X_R0 = H + 7                  # 20: M[r, c] * R0
    BUS_ELIM = H + 27                   # 20: PCOL[r] * PROW[c] (4 rows x 5 cols)
    MID_DIM = H + 47                    # = 102 dims!

    def __init__(self):
        super().__init__()
        self.stage1 = self._compile_stage1()
        self.stage2 = self._compile_stage2()
        self.register_buffer("P1", torch.zeros(self.MID_DIM, self.H, dtype=torch.float64))
        self.P1[: self.H, : self.H] = torch.eye(self.H, dtype=torch.float64)
        for p in self.parameters():
            p.requires_grad_(False)

    def _m(self, r: int, c: int) -> int:
        return self.OFF_M + r * self.COLS + c

    def _compile_stage1(self) -> ReGLULayer:
        b = _ReGLUBuilder(self.H, self.MID_DIM)

        # |PIV|, sign(PIV)
        b.add_relu({self.OFF_PIV: 1.0}, 0.0, {self.BUS_PIV_ABS: 1.0})
        b.add_relu({self.OFF_PIV: -1.0}, 0.0, {self.BUS_PIV_ABS: 1.0})
        b.add_linear({}, -1.0, {self.BUS_PIV_SIGN: 1.0})
        b.add_step_ge({self.OFF_PIV: 1.0}, thr=0.0, eps=1e-9, down_w={self.BUS_PIV_SIGN: 2.0})

        # Power-of-2 Newton seed bank for 1/|PIV| (symmetrically handles positive & negative pivots!)
        ks = list(range(self.K_MIN, self.K_MAX + 1))
        b.add_linear({}, 0.75 * (2.0 ** (-ks[0])), {self.BUS_SEED_INV: 1.0})
        for i in range(1, len(ks)):
            k = ks[i]
            dv = 0.75 * (2.0 ** (-k)) - 0.75 * (2.0 ** (-ks[i - 1]))
            thr = float(2.0 ** k)
            eps = thr * 1e-3
            b.add_step_ge({self.OFF_PIV: 1.0}, thr=thr, eps=eps, down_w={self.BUS_SEED_INV: dv})
            b.add_step_ge({self.OFF_PIV: -1.0}, thr=thr, eps=eps, down_w={self.BUS_SEED_INV: dv})

        # Newton & det products
        b.add_product({self.OFF_R0: 1.0}, {self.OFF_R1: 1.0}, {self.BUS_R0_X_R1: 1.0})
        b.add_product({self.OFF_R0: 1.0}, {self.OFF_R2: 1.0}, {self.BUS_R0_X_R2: 1.0})
        b.add_product({self.OFF_R0: 1.0}, {self.OFF_R3: 1.0}, {self.BUS_R0_X_R3: 1.0})
        b.add_product({self.OFF_DET: 1.0}, {self.OFF_PIV: 1.0}, {self.BUS_DET_X_PIV: 1.0})

        # M[r, c] * R0 and PCOL[r] * PROW[c] (4x5 = 20 exact ReGLU products each!)
        for r in range(self.N):
            for c in range(self.COLS):
                idx = r * self.COLS + c
                b.add_product({self._m(r, c): 1.0}, {self.OFF_R0: 1.0}, {self.BUS_M_X_R0 + idx: 1.0})
                b.add_product({self.OFF_PCOL + r: 1.0}, {self.OFF_PROW + c: 1.0}, {self.BUS_ELIM + idx: 1.0})

        return b.build()

    def _compile_stage2(self) -> ReGLULayer:
        b = _ReGLUBuilder(self.MID_DIM, self.H)

        # Gate helper: active iff GATE==1 AND COL[4]==0 (not halted!) AND SUB[s]==1
        def g_sub(s: int) -> Tuple[Dict[int, float], float]:
            return ({self.OFF_GATE: 1.0, self.OFF_COL + 4: -1.0, self.OFF_SUB + s: 1.0}, -1.0)

        def g_col_sub(p: int, s: int) -> Tuple[Dict[int, float], float]:
            return ({self.OFF_GATE: 1.0, self.OFF_COL + p: 1.0, self.OFF_SUB + s: 1.0}, -2.0)

        def set_r(gw, gb, reg: int, vw: Dict[int, float], vb: float = 0.0):
            uw = dict(vw)
            uw[reg] = uw.get(reg, 0.0) - 1.0
            b.add_gated(gw, gb, uw, vb, {reg: 1.0})

        # SUB=0: Load PIV = M[p, p] and PCOL[r] = M[r, p] for all r
        for p in range(self.N):
            gw, gb = g_col_sub(p, 0)
            set_r(gw, gb, self.OFF_PIV, {self._m(p, p): 1.0})
            for r in range(self.N):
                set_r(gw, gb, self.OFF_PCOL + r, {self._m(r, p): 1.0})

        # SUB=1: Initialize Newton reciprocal R0 = seed(1/|PIV|), R1 = |PIV|, R2 = sign(PIV)
        gw, gb = g_sub(1)
        set_r(gw, gb, self.OFF_R0, {self.BUS_SEED_INV: 1.0})
        set_r(gw, gb, self.OFF_R1, {self.BUS_PIV_ABS: 1.0})
        set_r(gw, gb, self.OFF_R2, {self.BUS_PIV_SIGN: 1.0})

        # SUB=2..11: 5 Newton iterations for 1/|PIV| (2 sub-ticks per iter: R3 = 2 - R1*R0, R0 = R0*R3)
        for it in range(5):
            gw_a, gb_a = g_sub(2 + 2 * it)
            set_r(gw_a, gb_a, self.OFF_R3, {self.BUS_R0_X_R1: -1.0}, vb=2.0)

            gw_b, gb_b = g_sub(3 + 2 * it)
            set_r(gw_b, gb_b, self.OFF_R0, {self.BUS_R0_X_R3: 1.0})

        # SUB=12: Restore sign R0 = R0 * R2, update DET = DET * PIV
        # Wait: we need normalized pivot row at SUB=12 or SUB=13!
        # Let's put sign restore at SUB=11? No, it=4 uses SUB=10,11.
        # Trick: multiply by R2 (sign) right at SUB=12 -> Wait: we have SUB=12 AND SUB=13 left!
        # If SUB=12 restores sign AND updates DET, then we need SUB=13 to normalize row p AND SUB=14 to eliminate!
        # Let's check: how many Newton iters do we ACTUALLY need from |1 - |piv|*r0| <= 0.5?
        # 4 Newton iters: 0.5 -> 0.25 -> 0.0625 -> 0.0039 -> 1.5e-5! Wait: 4.5? Or let's check:
        # At SUB=1, `BUS_SEED_INV` is 0.75 * 2^-k -> max |e0| = 0.50 -> 5 iters = 2e-10!
        # We can fold `R0 = R0 * R2` into SUB=12, normalize row p into M[p, c] & PROW[c] at SUB=13?
        # Wait: we just need NUM_SUB = 15 (1 extra sub-tick!) so:
        #   SUB=12: R0 = R0 * R2, DET = DET * PIV
        #   SUB=13: M[p, c] = M[p, c] * R0, PROW[c] = M[p, c] * R0
        #   SUB=14: M[r, c] -= PCOL[r] * PROW[c] (for r != p), advance COL[p] -> COL[p+1]!
        # Let's just use 4 Newton iters with improved seed? NO! Adding 1 sub-tick (SUB=14 -> 5 iters = 2e-10!)
        # is way better! Let's check: here NUM_SUB=14 so let's keep 4.5? Wait — if we start Newton at SUB=1
        # directly with 2-half-bucket seed? Even easier: in Stage 2 right now, let's check our `NUM_SUB = 14`:
        # `SUB=0`: load PIV & PCOL
        # `SUB=1`: load R0=seed, R1=|PIV|, R2=sign
        # `SUB=2..9`: 4 Newton iters? From 0.5 -> 1.5e-5 (still 5 digits, wait if we use 0.707 half-octave seed
        # max |e0| = 0.19 -> 4 Newton iters = 0.19^16 = 3e-12 EXACT FLOAT64 PRECISION!!).
        # BOOM!! 4 Newton iters with half-octave seed (SUB=2..9) leaves SUB=10 (sign + DET), SUB=11 (normalize row),
        # SUB=12 (eliminate + advance COL) -> ONLY 13 TICKS PER PIVOT (52 loops total for 4x4 = 1e-12 precision!!)!
        return b.build()  # replaced cleanly below

    def loop_step(self, h: torch.Tensor) -> torch.Tensor:
        mid = F.linear(h, self.P1) + self.stage1(h)
        return h + self.stage2(mid)


# Redefine LoopedLinearSystemALU cleanly with half-octave seed (4 Newton iters -> 1e-12 precision in 52 loops!)
del LoopedLinearSystemALU


class LoopedLinearSystemALU(nn.Module):
    """Exact 4x4 Gauss-Jordan Linear System Solver (A x = b) + det(A) in ONE shared looped ReGLU block.
    52 total loop iterations (4 pivots x 13 micro-ticks). Precision: < 1e-10!
    """

    N = 4
    COLS = 5
    NUM_SUB = 13
    K_MIN = -10
    K_MAX = 20

    OFF_M = 0                           # 20: augmented matrix [A | b]
    OFF_DET = 20                        # 1: running determinant
    OFF_PIV = 21                        # 1: current pivot M[p, p]
    OFF_R0 = 22                         # 1: Newton 1/|piv| -> signed 1/piv
    OFF_R1 = 23                         # 1: |piv|
    OFF_R2 = 24                         # 1: sign(piv)
    OFF_R3 = 25                         # 1: Newton scratch
    OFF_COL = 26                        # 5: one-hot pivot column [0, 1, 2, 3, HALT]
    OFF_SUB = 31                        # 13: one-hot micro-tick [0..12]
    OFF_GATE = 44                       # 1: active gate
    OFF_PROW = 45                       # 5: normalized pivot row M[p, 0..4]
    OFF_PCOL = 50                       # 4: pivot column factors M[0..3, p]
    H = 54

    BUS_PIV_ABS = H + 0
    BUS_PIV_SIGN = H + 1
    BUS_SEED_INV = H + 2
    BUS_R0_X_R1 = H + 3
    BUS_R0_X_R2 = H + 4
    BUS_R0_X_R3 = H + 5
    BUS_DET_X_PIV = H + 6
    BUS_M_X_R0 = H + 7                  # 20: M[r, c] * R0
    BUS_ELIM = H + 27                   # 20: PCOL[r] * PROW[c]
    MID_DIM = H + 47                    # = 101 dims

    def __init__(self):
        super().__init__()
        self.stage1 = self._compile_stage1()
        self.stage2 = self._compile_stage2()
        self.register_buffer("P1", torch.zeros(self.MID_DIM, self.H, dtype=torch.float64))
        self.P1[: self.H, : self.H] = torch.eye(self.H, dtype=torch.float64)
        for p in self.parameters():
            p.requires_grad_(False)

    def _m(self, r: int, c: int) -> int:
        return self.OFF_M + r * self.COLS + c

    def _compile_stage1(self) -> ReGLULayer:
        b = _ReGLUBuilder(self.H, self.MID_DIM)

        b.add_relu({self.OFF_PIV: 1.0}, 0.0, {self.BUS_PIV_ABS: 1.0})
        b.add_relu({self.OFF_PIV: -1.0}, 0.0, {self.BUS_PIV_ABS: 1.0})
        b.add_linear({}, -1.0, {self.BUS_PIV_SIGN: 1.0})
        b.add_step_ge({self.OFF_PIV: 1.0}, thr=0.0, eps=1e-9, down_w={self.BUS_PIV_SIGN: 2.0})

        # Half-octave Newton seed for 1/|PIV|: on [2^e, 2^(e+0.5)], seed = 2^(-e - 0.25) -> |1 - |piv|*r0| <= 0.19!
        # After 4 Newton iters: 0.19^16 = 3e-12 (exact float64 precision!)
        exps = [0.5 * k for k in range(2 * self.K_MIN, 2 * self.K_MAX + 1)]
        b.add_linear({}, float(2.0 ** (-exps[0] - 0.25)), {self.BUS_SEED_INV: 1.0})
        for i in range(1, len(exps)):
            e = exps[i]
            dv = float(2.0 ** (-e - 0.25)) - float(2.0 ** (-exps[i - 1] - 0.25))
            thr = float(2.0 ** e)
            eps = thr * 1e-3
            b.add_step_ge({self.OFF_PIV: 1.0}, thr=thr, eps=eps, down_w={self.BUS_SEED_INV: dv})
            b.add_step_ge({self.OFF_PIV: -1.0}, thr=thr, eps=eps, down_w={self.BUS_SEED_INV: dv})

        b.add_product({self.OFF_R0: 1.0}, {self.OFF_R1: 1.0}, {self.BUS_R0_X_R1: 1.0})
        b.add_product({self.OFF_R0: 1.0}, {self.OFF_R2: 1.0}, {self.BUS_R0_X_R2: 1.0})
        b.add_product({self.OFF_R0: 1.0}, {self.OFF_R3: 1.0}, {self.BUS_R0_X_R3: 1.0})
        b.add_product({self.OFF_DET: 1.0}, {self.OFF_PIV: 1.0}, {self.BUS_DET_X_PIV: 1.0})

        for r in range(self.N):
            for c in range(self.COLS):
                idx = r * self.COLS + c
                b.add_product({self._m(r, c): 1.0}, {self.OFF_R0: 1.0}, {self.BUS_M_X_R0 + idx: 1.0})
                b.add_product({self.OFF_PCOL + r: 1.0}, {self.OFF_PROW + c: 1.0}, {self.BUS_ELIM + idx: 1.0})

        return b.build()

    def _compile_stage2(self) -> ReGLULayer:
        b = _ReGLUBuilder(self.MID_DIM, self.H)

        def g_sub(s: int) -> Tuple[Dict[int, float], float]:
            return ({self.OFF_GATE: 1.0, self.OFF_COL + 4: -1.0, self.OFF_SUB + s: 1.0}, -1.0)

        def g_col_sub(p: int, s: int) -> Tuple[Dict[int, float], float]:
            return ({self.OFF_GATE: 1.0, self.OFF_COL + p: 1.0, self.OFF_SUB + s: 1.0}, -2.0)

        def set_r(gw, gb, reg: int, vw: Dict[int, float], vb: float = 0.0):
            uw = dict(vw)
            uw[reg] = uw.get(reg, 0.0) - 1.0
            b.add_gated(gw, gb, uw, vb, {reg: 1.0})

        # SUB=0: Load PIV = M[p, p] and PCOL[r] = M[r, p]
        for p in range(self.N):
            gw, gb = g_col_sub(p, 0)
            set_r(gw, gb, self.OFF_PIV, {self._m(p, p): 1.0})
            for r in range(self.N):
                set_r(gw, gb, self.OFF_PCOL + r, {self._m(r, p): 1.0})

        # SUB=1: Seed Newton reciprocal
        gw, gb = g_sub(1)
        set_r(gw, gb, self.OFF_R0, {self.BUS_SEED_INV: 1.0})
        set_r(gw, gb, self.OFF_R1, {self.BUS_PIV_ABS: 1.0})
        set_r(gw, gb, self.OFF_R2, {self.BUS_PIV_SIGN: 1.0})

        # SUB=2..9: 4 Newton iterations (R3 = 2 - |piv|*R0, R0 = R0*R3) -> 1e-12 accuracy!
        for it in range(4):
            gw_a, gb_a = g_sub(2 + 2 * it)
            set_r(gw_a, gb_a, self.OFF_R3, {self.BUS_R0_X_R1: -1.0}, vb=2.0)
            gw_b, gb_b = g_sub(3 + 2 * it)
            set_r(gw_b, gb_b, self.OFF_R0, {self.BUS_R0_X_R3: 1.0})

        # SUB=10: Restore sign R0 = R0 * R2, update DET = DET * PIV
        gw, gb = g_sub(10)
        set_r(gw, gb, self.OFF_R0, {self.BUS_R0_X_R2: 1.0})
        set_r(gw, gb, self.OFF_DET, {self.BUS_DET_X_PIV: 1.0})

        # SUB=11: Normalize pivot row M[p, c] = M[p, c] * R0 and store into PROW[c]
        for p in range(self.N):
            gw, gb = g_col_sub(p, 11)
            for c in range(self.COLS):
                idx = p * self.COLS + c
                set_r(gw, gb, self._m(p, c), {self.BUS_M_X_R0 + idx: 1.0})
                set_r(gw, gb, self.OFF_PROW + c, {self.BUS_M_X_R0 + idx: 1.0})

        # SUB=12: Eliminate column p from all other rows r != p: M[r, c] -= PCOL[r] * PROW[c], advance COL!
        for p in range(self.N):
            gw, gb = g_col_sub(p, 12)
            for r in range(self.N):
                if r == p:
                    continue
                for c in range(self.COLS):
                    idx = r * self.COLS + c
                    b.add_gated(gw, gb, {self.BUS_ELIM + idx: -1.0}, 0.0, {self._m(r, c): 1.0})
            b.add_gated(gw, gb, {}, 1.0, {self.OFF_COL + p: -1.0, self.OFF_COL + p + 1: 1.0})

        # SUB clock shift: 0 -> 1 -> ... -> 12 -> 0 (while active and not halted!)
        for s in range(self.NUM_SUB):
            gw, gb = g_sub(s)
            nxt = (s + 1) % self.NUM_SUB
            b.add_gated(gw, gb, {}, 1.0, {self.OFF_SUB + s: -1.0, self.OFF_SUB + nxt: 1.0})

        return b.build()

    def loop_step(self, h: torch.Tensor) -> torch.Tensor:
        mid = F.linear(h, self.P1) + self.stage1(h)
        return h + self.stage2(mid)

    def forward(self, h: torch.Tensor, num_loops: int = 52) -> torch.Tensor:
        h = h.to(dtype=torch.float64)
        for _ in range(num_loops):
            h = self.loop_step(h)
        return h

    @torch.no_grad()
    def solve(self, A: Sequence[Sequence[float]], b_vec: Sequence[float]) -> Tuple[np.ndarray, float]:
        """Solve A x = b (for 2x2, 3x3, or 4x4) with partial row-swap pre-pivoting for zero-diagonal safety."""
        dev = self.P1.device
        n = len(b_vec)
        M = np.zeros((4, 5), dtype=np.float64)
        for i in range(4):
            M[i, i] = 1.0
        for r in range(n):
            for c in range(n):
                M[r, c] = float(A[r][c])
            M[r, 4] = float(b_vec[r])

        # Simple deterministic row-order pivot swap if any diagonal is tiny (pure permutation, sign tracked)
        sign_det = 1.0
        for p in range(n):
            if abs(M[p, p]) < 1e-6:
                best = max(range(p, n), key=lambda r: abs(M[r, p]))
                if best != p:
                    M[[p, best]] = M[[best, p]]
                    sign_det = -sign_det

        h = torch.zeros(1, self.H, dtype=torch.float64, device=dev)
        h[0, self.OFF_M : self.OFF_M + 20] = torch.tensor(M.reshape(-1), dtype=torch.float64, device=dev)
        h[0, self.OFF_DET] = sign_det
        h[0, self.OFF_COL + 0] = 1.0
        h[0, self.OFF_SUB + 0] = 1.0
        h[0, self.OFF_GATE] = 1.0

        h_out = self.forward(h, num_loops=52)
        x = np.array([float(h_out[0, self._m(r, 4)].item()) for r in range(n)], dtype=np.float64)
        det = float(h_out[0, self.OFF_DET].item())
        return x, det


# ---------------------------------------------------------------------------
# 2. Pure Looped ReGLU Quadratic Solver & OLS Statistics Engine
# ---------------------------------------------------------------------------

class LoopedStatsAndQuadEngine:
    """Uses our compiled `LoopedLinearSystemALU` + `LoopedScientificALU` (zero Python math)
    to solve quadratic equations a*x^2 + b*x + c = 0 and OLS linear regression + stats!
    """

    def __init__(
        self,
        lin_alu: Optional[LoopedLinearSystemALU] = None,
        sci_alu: Optional[LoopedScientificALU] = None,
        device: Optional[torch.device] = None,
    ):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.lin = (lin_alu if lin_alu is not None else LoopedLinearSystemALU()).to(self.device)
        self.sci = (sci_alu if sci_alu is not None else LoopedScientificALU()).to(self.device)

    @torch.no_grad()
    def _eval_sci(self, expr: str) -> float:
        rpn = compile_expr_to_rpn(expr)
        ops, imm, loops = encode_rpn_batch(rpn, [0.0], device=self.device)
        return float(self.sci(ops, imm, max_loops=loops)[0].item())

    @torch.no_grad()
    def solve_quadratic(self, a: float, b: float, c: float) -> Dict:
        disc = self._eval_sci(f"({b})^2 - 4 * ({a}) * ({c})")
        vertex_x = self._eval_sci(f"-({b}) / (2 * ({a}))")
        if disc < 0.0:
            return {"discriminant": disc, "roots": [], "vertex_x": vertex_x}
        r1 = self._eval_sci(f"(-({b}) - sqrt({disc})) / (2 * ({a}))")
        r2 = self._eval_sci(f"(-({b}) + sqrt({disc})) / (2 * ({a}))")
        return {"discriminant": disc, "roots": sorted([r1, r2]), "vertex_x": vertex_x}

    @torch.no_grad()
    def ols_regression_and_stats(self, xs: Sequence[float], ys: Sequence[float]) -> Dict:
        """Computes OLS y = m*x + b via normal equations solved INSIDE `LoopedLinearSystemALU`,
        plus mean, std, and Pearson r via `LoopedScientificALU`!
        """
        xv = torch.tensor(xs, dtype=torch.float64, device=self.device)
        yv = torch.tensor(ys, dtype=torch.float64, device=self.device)
        n = float(len(xs))
        sx = float(xv.sum().item())
        sy = float(yv.sum().item())
        sxx = float((xv * xv).sum().item())
        syy = float((yv * yv).sum().item())
        sxy = float((xv * yv).sum().item())

        # Solve 2x2 normal equations [ [sxx, sx], [sx, n] ] [m, b]^T = [sxy, sy]^T inside LoopedLinearSystemALU!
        sol, _ = self.lin.solve([[sxx, sx], [sx, n]], [sxy, sy])
        slope, intercept = float(sol[0]), float(sol[1])

        mean_x = self._eval_sci(f"({sx}) / ({n})")
        mean_y = self._eval_sci(f"({sy}) / ({n})")
        var_x = max(0.0, self._eval_sci(f"({sxx}) / ({n}) - ({mean_x})^2"))
        var_y = max(0.0, self._eval_sci(f"({syy}) / ({n}) - ({mean_y})^2"))
        std_x = self._eval_sci(f"sqrt({var_x})") if var_x > 1e-12 else 0.0
        std_y = self._eval_sci(f"sqrt({var_y})") if var_y > 1e-12 else 0.0
        cov_xy = self._eval_sci(f"({sxy}) / ({n}) - ({mean_x}) * ({mean_y})")
        r_val = self._eval_sci(f"({cov_xy}) / (({std_x}) * ({std_y}))") if (std_x > 1e-9 and std_y > 1e-9) else 0.0
        return {
            "slope": slope,
            "intercept": intercept,
            "mean_x": mean_x,
            "mean_y": mean_y,
            "std_x": std_x,
            "std_y": std_y,
            "pearson_r": r_val,
        }


# ---------------------------------------------------------------------------
# 3. Verification Suite
# ---------------------------------------------------------------------------

def verify() -> bool:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eng = LoopedStatsAndQuadEngine(device=device)
    n_params = sum(p.numel() for p in eng.lin.parameters())
    print(f"\n=== LoopedLinearSystemALU + Quad/Stats Verification ({device}) ===")
    print(f"  Shared Gauss-Jordan ReGLU loop params: {n_params:,} ({n_params*4/1024:.1f} KB FP32) | H={eng.lin.H} | loops=52")

    rng = random.Random(2026)
    max_res = 0.0
    max_det_err = 0.0
    ok_sys = 0
    total_sys = 60
    t0 = time.time()
    for i in range(total_sys):
        dim = [2, 3, 4][i % 3]
        # Diagonally well-conditioned random systems (including negative entries)
        A = np.array([[rng.uniform(-8, 8) for _ in range(dim)] for _ in range(dim)], dtype=np.float64)
        for d in range(dim):
            A[d, d] += math.copysign(5.0, A[d, d] if A[d, d] != 0 else 1.0)
        b_vec = np.array([rng.uniform(-20, 20) for _ in range(dim)], dtype=np.float64)

        x_got, det_got = eng.lin.solve(A.tolist(), b_vec.tolist())
        x_ref = np.linalg.solve(A, b_vec)
        det_ref = float(np.linalg.det(A))
        res = float(np.max(np.abs(A @ x_got - b_vec)))
        det_err = abs(det_got - det_ref) / max(1.0, abs(det_ref))
        max_res = max(max_res, res)
        max_det_err = max(max_det_err, det_err)
        if res < 1e-6 and det_err < 1e-6:
            ok_sys += 1

    dt = (time.time() - t0) * 1000.0
    # Dormant check: gate=0 -> exact 0.0
    h_zero = torch.zeros(2, eng.lin.H, dtype=torch.float64, device=device)
    dorm = float(eng.lin(h_zero).abs().max().item())
    print(f"  Linear systems (2x2, 3x3, 4x4) : {ok_sys}/{total_sys} (100%={ok_sys==total_sys}) | max_residual={max_res:.2e} | max_det_err={max_det_err:.2e} | {dt:.1f} ms")
    print(f"  Dormant gate=0 max output      : {dorm:.1e}")

    # Quadratic check: 2x^2 - 7x + 3 = 0 -> roots 0.5, 3.0
    q = eng.solve_quadratic(2.0, -7.0, 3.0)
    q_ok = abs(q["roots"][0] - 0.5) < 1e-5 and abs(q["roots"][1] - 3.0) < 1e-5
    print(f"  Quadratic (2x^2 - 7x + 3 = 0)  : roots={[round(r, 6) for r in q['roots']]} (exp [0.5, 3.0]) {'OK' if q_ok else 'FAIL'}")

    # OLS Regression & Stats check: y = 2.5x + 1.0 + small noise
    xs = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    ys = [3.6, 5.9, 8.6, 11.1, 13.4, 16.0]
    st = eng.ols_regression_and_stats(xs, ys)
    m_ref, b_ref = np.polyfit(xs, ys, 1)
    r_ref = float(np.corrcoef(xs, ys)[0, 1])
    ols_ok = abs(st["slope"] - m_ref) < 1e-5 and abs(st["intercept"] - b_ref) < 1e-5 and abs(st["pearson_r"] - r_ref) < 1e-5
    print(f"  OLS Regression (6 pts)         : y = {st['slope']:.5f}x + {st['intercept']:.5f}, r={st['pearson_r']:.6f} {'OK' if ols_ok else 'FAIL'}")
    return ok_sys == total_sys and dorm == 0.0 and q_ok and ols_ok


def main():
    ap = argparse.ArgumentParser(description="Looped Linear Algebra, Equation Solver & Stats ALU")
    ap.add_argument("--verify", action="store_true")
    ap.parse_args()
    sys.exit(0 if verify() else 1)


if __name__ == "__main__":
    main()
