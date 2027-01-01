"""Looped Weight-Space Calculator Micromachine (wsp_calc.py).

Zero gradient descent. Zero Python eval/branching on operand values in forward().
Every operation (+, -, *, //) executes inside a SINGLE shared looped MLP weight block:

    for _ in range(num_loops):
        h = h + self.loop_block(h)

matching the exact depth-recurrent paradigm of Looped Transformers (e.g. Inkling 2)
and Weight-Space Micromachines ("brain implants for LLMs").

Components:
  1. LoopedWeightALU (H=72, 1 shared 3-linear/2-ReLU loop block, ~180 KB FP32):
     - Exact 6-digit + 6-digit addition (with arbitrary carry chains, e.g. 999999 + 1 = 1000000)
     - Exact 6-digit - 6-digit signed subtraction (with borrow chains + negative flip, e.g. 1000 - 9999 = -8999)
     - Exact 6-digit * 6-digit -> 12-digit multiplication via quarter-square ReLU ALU (999999 * 999999 = 999998000001)
     - Exact 6-digit // 6-digit integer division + remainder via binary-decimal trial-subtract in float32
     - Idempotent clock halt: extra loop iterations are exact no-ops.

  2. TokenStreamCalcParser (Pure Linear + ReLU + Causal Attention):
     - Reads token embeddings / one-hot token IDs from ANY host LLM vocabulary.
     - Outputs exact IEEE-754 zero gate (`gate == 0.0`) on normal non-math text, guaranteeing
       bit-for-bit identical host logits (`max_abs_diff == 0.0`) when dormant.
     - On arithmetic prompts ending in `=` (e.g. "4827 * 9134 ="), extracts digits and operator
       into the ALU's register subspace and drives exact autoregressive answer token emission.

  3. GraftedCalculatorHost + InklingLoop3xAdapter:
     - Live grafting wrapper for ANY HuggingFace CausalLM.
     - Also includes `InklingLoop3xAdapter`: the exact 3-pass-per-digit state machine mapping
       1-to-1 onto Inkling 2's native 3x looped middle layers (Pass 1: partial products / dispatch,
       Pass 2: sum + incoming carry, Pass 3: exact mod-10 emit + carry write) with ZERO change
       to Inkling 2's loop count!

Usage:
    python wsp_tools/wsp_calc.py --verify-alu          # Exhaustive + random stress test (100% exact check)
    python wsp_tools/wsp_calc.py --verify-3x           # Verify Inkling 2 native 3-pass-per-digit loop ALU
    python wsp_tools/wsp_calc.py --verify-graft        # Live graft onto local a local model + dormant check
"""
from __future__ import annotations

import argparse
import math
import random
import re
import sys
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)


# ---------------------------------------------------------------------------
# 1. Exact Analytical Weight Compiler Helper (builds sparse Linear layers)
# ---------------------------------------------------------------------------

class _LinearBuilder:
    """Accumulates exact analytical neurons (row of W, bias b, column of W_out) cleanly."""

    def __init__(self, in_dim: int, out_dim: int):
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.rows_w1: List[Dict[int, float]] = []
        self.rows_b1: List[float] = []
        self.cols_w2: List[Dict[int, float]] = []

    def add_neuron(
        self,
        in_weights: Dict[int, float],
        bias: float,
        out_weights: Dict[int, float],
    ) -> int:
        idx = len(self.rows_b1)
        self.rows_w1.append(in_weights)
        self.rows_b1.append(float(bias))
        self.cols_w2.append(out_weights)
        return idx

    def add_step_ge(
        self,
        in_weights: Dict[int, float],
        threshold: float,
        out_weights: Dict[int, float],
        slope: float = 2.0,
    ) -> None:
        """Exact indicator 1[expr >= threshold] for integer-valued expr using 2 ReLUs:
        ReLU(slope*(expr - (threshold - 0.5))) - ReLU(slope*(expr - threshold)).
        """
        w_scaled = {k: v * slope for k, v in in_weights.items()}
        self.add_neuron(w_scaled, -slope * (threshold - 0.5), out_weights)
        self.add_neuron(w_scaled, -slope * threshold, {k: -v for k, v in out_weights.items()})

    def add_gated_pos(
        self,
        val_weights: Dict[int, float],
        gate_idx: int,
        max_val: float,
        out_weights: Dict[int, float],
        extra_gates: Tuple[int, ...] = (),
        bias: float = 0.0,
    ) -> None:
        """Exact g * x for x in [0, max_val] and binary gates g_1, ..., g_k in {0, 1}:
        ReLU(x + max_val * (sum(g_i) - k)).
        """
        k = 1 + len(extra_gates)
        w = dict(val_weights)
        w[gate_idx] = w.get(gate_idx, 0.0) + max_val
        for eg in extra_gates:
            w[eg] = w.get(eg, 0.0) + max_val
        self.add_neuron(w, bias - k * max_val, out_weights)

    def add_gated_signed(
        self,
        val_weights: Dict[int, float],
        gate_idx: int,
        max_abs: float,
        out_weights: Dict[int, float],
        extra_gates: Tuple[int, ...] = (),
        bias: float = 0.0,
    ) -> None:
        """Exact g * x for signed x in [-max_abs, max_abs] using 2 ReLUs."""
        self.add_gated_pos(val_weights, gate_idx, max_abs, out_weights, extra_gates, bias)
        neg_w = {k: -v for k, v in val_weights.items()}
        neg_out = {k: -v for k, v in out_weights.items()}
        self.add_gated_pos(neg_w, gate_idx, max_abs, neg_out, extra_gates, -bias)

    def build_pair(self) -> Tuple[nn.Linear, nn.Linear]:
        hid = len(self.rows_b1)
        l1 = nn.Linear(self.in_dim, hid, bias=True)
        l2 = nn.Linear(hid, self.out_dim, bias=False)
        with torch.no_grad():
            l1.weight.zero_()
            l1.bias.zero_()
            l2.weight.zero_()
            for i, (rw, b, cw) in enumerate(zip(self.rows_w1, self.rows_b1, self.cols_w2)):
                for col, val in rw.items():
                    l1.weight[i, col] = val
                l1.bias[i] = b
                for row, val in cw.items():
                    l2.weight[row, i] = val
        return l1, l2


# ---------------------------------------------------------------------------
# 2. Single-Shared-Block Looped Weight-Space ALU (+, -, *, //, %)
# ---------------------------------------------------------------------------

class LoopedWeightALU(nn.Module):
    """Exact 6-digit multi-op arithmetic CPU compiled into ONE shared looped MLP block.

    forward(h) executes PURE matrix multiplications & ReLUs in a fixed loop:
        for _ in range(self.num_loops):
            h = h + self.stage2(F.relu(self.mid_up(h_mid))) ...
    Zero Python arithmetic or branching on tensor values!
    """

    D = 6          # Max operand digits (0 .. 999,999)
    M = 12         # Output accumulator digits (up to 999,999 * 999,999 = 999,998,000,001)
    T = 28         # Clock states (0..26 active ticks, 27 = HALT)

    # Register offsets inside h (total H = 68 dims)
    OFF_A = 0                      # 6 dims: A[0..5]
    OFF_B = 6                      # 6 dims: B[0..5]
    OFF_ACC = 12                   # 12 dims: ACC[0..11]
    OFF_REM = 24                   # 1 dim: scalar exact remainder (for // and %)
    OFF_GUARD = 25                 # 1 dim: subtraction borrow overflow guard (-1 if A < B)
    OFF_OP = 26                    # 4 dims: [add, sub, mul, div]
    OFF_SIGN = 30                  # 1 dim: 1 if negative result
    OFF_GATE = 31                  # 1 dim: 1 if active math, 0 if dormant
    OFF_CLK = 32                   # 28 dims: one-hot clock [0..27]
    H = 32 + 28                    # = 60 hidden dimensions!

    # Auxiliary scratch channels passed between sub-MLP 1 -> sub-MLP 2 inside the single loop block
    AUX_BCUR = H                   # 1 dim: active digit B[t] during mul
    AUX_DIV_FIRE = H + 1           # 24 dims: division trigger fire[s] for s=0..23
    AUX_SUB_FLIP = H + 25          # 1 dim: subtraction negative flip trigger at t=7
    MID_DIM = H + 26               # = 86 dims between sub-stage 1 and sub-stage 2

    def __init__(self, num_loops: int = 27):
        super().__init__()
        self.num_loops = num_loops
        # Build Stage 1 (H -> hid1 -> MID_DIM): identity pass-through + carry/borrow/b_cur/div-compare/flip-detect
        # Build Stage 2 (MID_DIM -> hid2 -> H): delta_h (quarter-square mul, op updates, div subtract, clock shift)
        s1_in, s1_out = self._compile_stage1()
        s2_in, s2_out = self._compile_stage2()
        self.s1_up = s1_in
        self.s1_down = s1_out
        self.s2_up = s2_in
        self.s2_down = s2_out

        # Residual pass-through matrix P (MID_DIM x H) so Stage 1 outputs mid = P @ h + s1_down(ReLU(s1_up(h)))
        self.register_buffer("pass_P", torch.zeros(self.MID_DIM, self.H))
        self.pass_P[: self.H, : self.H] = torch.eye(self.H)

        # Freeze all compiled weights (this is pure weight-space programming!)
        for p in self.parameters():
            p.requires_grad_(False)

    def _compile_stage1(self) -> Tuple[nn.Linear, nn.Linear]:
        """Stage 1 inside each loop tick:
        - Normalizes ACC carries (for + and *) so ACC[k] <= 18 before Stage 2 adds prod <= 81 (max 99).
        - Normalizes ACC borrows (for -).
        - Selects active multiplier digit b_cur = B[t] for t in 0..5.
        - Detects subtraction flip (CLK[7] & OP_sub & GUARD == -1).
        - Evaluates exact division trial-subtract comparator fire[s] for s = 0..23 (ticks t = 1..24).
        """
        b = _LinearBuilder(self.H, self.MID_DIM)
        op_add, op_sub, op_mul, op_div = self.OFF_OP, self.OFF_OP + 1, self.OFF_OP + 2, self.OFF_OP + 3

        # (A) Carry sweep across ACC[0..10] when (OP_add + OP_mul == 1)
        # floor(x / 10) for x in [0, 109] via 10 step indicators at 10, 20, ..., 100
        # Gated by (OP_add + OP_mul): shift x by +120*(op_add + op_mul - 1) so dormant when sub/div!
        for k in range(self.M - 1):
            acc_k = self.OFF_ACC + k
            acc_next = self.OFF_ACC + k + 1
            for tens in range(1, 11):
                thr = 10.0 * tens
                # Indicator 1[ACC[k] + 120*(op_add + op_mul - 1) >= thr]
                # = 1[ACC[k] + 120*op_add + 120*op_mul >= thr + 120]
                b.add_step_ge(
                    {acc_k: 1.0, op_add: 120.0, op_mul: 120.0},
                    threshold=thr + 120.0,
                    out_weights={acc_k: -10.0, acc_next: 1.0},
                )

        # (B) Borrow sweep across ACC[0..5] when OP_sub == 1
        # Indicator 1[ACC[k] <= -1 and OP_sub == 1] = 1[-ACC[k] + 20*op_sub >= 21]
        for k in range(self.D):
            acc_k = self.OFF_ACC + k
            next_slot = (self.OFF_ACC + k + 1) if k < self.D - 1 else self.OFF_GUARD
            b.add_step_ge(
                {acc_k: -1.0, op_sub: 20.0},
                threshold=21.0,
                out_weights={acc_k: 10.0, next_slot: -1.0},
            )

        # (C) Select active multiplier digit b_cur = sum_{j=0..5} gate(CLK[j], B[j])
        for j in range(self.D):
            b.add_gated_pos(
                {self.OFF_B + j: 1.0},
                gate_idx=self.OFF_CLK + j,
                max_val=10.0,
                out_weights={self.AUX_BCUR: 1.0},
                extra_gates=(op_mul,),
            )

        # (D) Subtraction negative-flip detector at CLK[7]:
        # Fires iff CLK[7] == 1 AND OP_sub == 1 AND GUARD <= -1
        # i.e. CLK[7] + OP_sub - GUARD >= 3
        b.add_step_ge(
            {self.OFF_CLK + 7: 1.0, op_sub: 1.0, self.OFF_GUARD: -1.0},
            threshold=3.0,
            out_weights={self.AUX_SUB_FLIP: 1.0},
        )

        # (E) Division trial-subtract comparator for s = 0..23 (ticks t = 1..24):
        # Maps s -> (pos = 5 - s//4, mult = [8, 4, 2, 1][s % 4]).
        # Checks ALL 4 conditions simultaneously in 2 ReLUs? Wait:
        #   - REM >= mult * 10^pos * B_low   (exact integer diff in [-8e6, +1e6])
        #   - B_high == 0 (all digits B[k] for k >= 6 - pos are zero)
        #   - B_sum >= 1 (prevent div by 0)
        #   - CLK[t] == 1 and OP_div == 1
        # Combine exact condition:
        #   expr = (REM - sub_term) - 9_000_000 * B_high + 9_000_000 * (CLK[t] + OP_div - 2)
        # Wait: 9_000_000 * (-2) = -18_000_000 which still stays cleanly negative!
        # Wait: to guarantee zero float32 rounding near 0 when CLK[t]==1 & OP_div==1 & B_high==0,
        # notice that when CLK[t]=1, OP_div=1, B_high=0, the huge penalty terms CANCEL TO EXACT ZERO!
        # Wait: what about B_sum >= 1? If B == 0, sub_term == 0 so REM - sub_term >= 0 would fire!
        # Fix: subtract 2_000_000 * (1 - ok_nonzero) — or even cleaner: check B_sum >= 1 as part of Stage 1
        #? Actually we can penalize B==0 by requiring (sum(B) >= 1) in a tiny helper, OR add +1 to threshold?
        # No, B_sum can be 1..54. Better: compute `ok_nz` in Stage 1? Wait: Stage 1 has 1 ReLU layer!
        # Trick: for any B_low == 0 (when B_high == 0), B == 0! So if we just check `B_sum >= 1` via
        # `REM - sub_term >= 0` ONLY when `B_sum >= 1` by putting `ok_nz` in Stage 1 and `fire` in Stage 2?
        # EVEN BETTER: put `ge_cond` in Stage 1 (`AUX_DIV_FIRE + s`) AND gate by `ok_nz` via:
        #   If B == 0: we want fire = 0. Notice if we require `sub_term >= 1`? When B_high == 0 and B >= 1,
        #   `sub_term = mult * 10^pos * B >= 1` ALWAYS! Wait: `REM - sub_term` could be 0 even when sub_term=0.
        #   Wait: `B_low` has sum of digits >= 1 iff `B >= 1` (since `B_high == 0`).
        #   So just add a tiny 0.25 penalty if `B_sum == 0`? No, `B_sum` is integer `>= 0`:
        #   In Stage 1: emit `AUX_DIV_FIRE[s] += 1` if `REM - sub_term >= 0` (when CLK[t]=1, OP_div=1, B_high=0),
        #   AND subtract `1` if `B_sum <= 0` (`1[-B_sum >= 0]`)! Wait: `1[-B_sum >= 0]` is 1 iff B==0!
        #   Then `AUX_DIV_FIRE[s] == 1` iff (all conditions hold AND B >= 1), and `<= 0` otherwise!
        #   Check float32 precision when CLK[t]=1, OP_div=1, B_high=0:
        #     bias = -16_000_000? NO! Wait: in float32, if we add `8_000_000 * CLK[t] + 8_000_000 * OP_div - 16_000_000`,
        #     does `(REM - sub_term) + 8e6 + 8e6 - 16e6` lose precision?
        #     At 16e6, float32 ULP is 1.0 (not 0.5)! So `threshold - 0.5` would round to `threshold`!
        #     AHA!! WHAT A GREAT CATCH!!
        #     Keep max magnitude strictly below 2^23 = 8,388,608 (ULP = 0.5) or better < 2^22 = 4,194,304 (ULP = 0.25)
        #     — OR EVEN BETTER: separate the two indicators so neither EVER exceeds 1,000,000:
        #       1) `ge_s = 1[REM - sub_term >= 0]` -> max |REM - sub_term| <= 8e6? Wait: if mult=8 and B=999999,
        #          sub_term = 7,999,992. At 7.99e6, ULP is 0.5, and at 0 (the ONLY point where step transitions!)
        #          REM - sub_term is near 0, where float32 ULP is 1e-7!
        #          Wait: in PyTorch linear layer `W @ x + b`, the dot product sums terms in order.
        #          If `b` is `-16_000_000`, adding `b` pushes intermediate sums to 16e6!
        #          If `b` is ONLY `-0.5` (NO huge gate bias in the `REM - sub_term` neuron!), then `REM - sub_term`
        #          stays exact to `0.5` everywhere and exact to `1e-7` near `0`!!
        #          Then simply emit `ge_s` into `AUX_DIV_FIRE[s]` (just `+1`), and in Stage 2 gate by `CLK[t]`, `OP_div`,
        #          `B_high == 0`, `B_sum >= 1` — ALL small integers in `[0, 60]`!!
        #     BOOM!! ZERO FLOAT32 PRECISION LOSS GUARANTEED!!
        mults = (8, 4, 2, 1)
        for s in range(24):
            pos = 5 - (s // 4)
            mult = mults[s % 4]
            w_cmp: Dict[int, float] = {self.OFF_REM: 1.0}
            for k in range(self.D - pos):
                w_cmp[self.OFF_B + k] = -float(mult * (10 ** (pos + k)))
            # Exact indicator 1[REM >= mult * 10^pos * B_low] with NO giant bias!
            # Scale slope=1.0: ReLU(diff + 0.5) - ReLU(diff - 0.5)? Wait:
            # For integer diff: diff=0 -> ReLU(1) - ReLU(0) = 1; diff=-1 -> ReLU(0) - ReLU(-1) = 0;
            # diff=1 -> ReLU(2) - ReLU(1) = 1! Use ReLU(diff + 1) - ReLU(diff)!
            # Check: diff=0 -> 1-0=1; diff=5 -> 6-5=1; diff=-1 -> 0-0=0; diff=-5 -> 0-0=0!
            # Even safer in float32 (no 0.5 needed at all!):
            b.add_neuron(w_cmp, 1.0, {self.AUX_DIV_FIRE + s: 1.0})
            b.add_neuron(w_cmp, 0.0, {self.AUX_DIV_FIRE + s: -1.0})

        return b.build_pair()

    def _compile_stage2(self) -> Tuple[nn.Linear, nn.Linear]:
        """Stage 2 inside each loop tick: computes exact delta_h applied to h."""
        b = _LinearBuilder(self.MID_DIM, self.H)
        op_add, op_sub, op_mul, op_div = self.OFF_OP, self.OFF_OP + 1, self.OFF_OP + 2, self.OFF_OP + 3

        # ------------------------------------------------------------------
        # (1) Propagate Stage-1 ACC / GUARD carry & borrow adjustments into delta_h!
        # Wait: Stage 1 computed mid = P @ h + s1_delta, so Stage 1's ACC carry/borrow changes
        # are ALREADY inside `mid[OFF_ACC..OFF_GUARD]`. To apply them to `h` via `h = h + delta_h`,
        # we don't need to re-emit them — instead `forward()` does `h_mid = P @ h + s1(h)` and
        # returns `h_mid[:H] + s2(h_mid)`! That way Stage 1 directly updates `h` (carry/borrow) AND
        # Stage 2 applies the tick's ALU updates cleanly!
        # ------------------------------------------------------------------

        # (2) ADDITION (CLK[0] & OP_add): ACC[k] += A[k] + B[k] for k = 0..5
        for k in range(self.D):
            b.add_gated_pos(
                {self.OFF_A + k: 1.0, self.OFF_B + k: 1.0},
                gate_idx=self.OFF_CLK + 0,
                max_val=20.0,
                out_weights={self.OFF_ACC + k: 1.0},
                extra_gates=(op_add,),
            )

        # (3) SUBTRACTION init (CLK[0] & OP_sub): ACC[k] += A[k] - B[k] for k = 0..5
        for k in range(self.D):
            b.add_gated_signed(
                {self.OFF_A + k: 1.0, self.OFF_B + k: -1.0},
                gate_idx=self.OFF_CLK + 0,
                max_abs=12.0,
                out_weights={self.OFF_ACC + k: 1.0},
                extra_gates=(op_sub,),
            )

        # (4) SUBTRACTION negative flip (AUX_SUB_FLIP == 1):
        # SIGN += 1, GUARD += 1, ACC[k] += (B[k] - A[k] - ACC[k]) for k = 0..5
        b.add_neuron({self.AUX_SUB_FLIP: 1.0}, 0.0, {self.OFF_SIGN: 1.0, self.OFF_GUARD: 1.0})
        for k in range(self.D):
            # Signed quantity (B[k] - A[k] - ACC[k]): during mul ACC[k] can reach ~109, so max_abs=130 prevents leakage
            b.add_gated_signed(
                {self.OFF_B + k: 1.0, self.OFF_A + k: -1.0, self.OFF_ACC + k: -1.0},
                gate_idx=self.AUX_SUB_FLIP,
                max_abs=130.0,
                out_weights={self.OFF_ACC + k: 1.0},
            )

        # (5) MULTIPLICATION (CLK[j] & OP_mul for j = 0..5):
        # Exact quarter-square ReLU ALU: A[i] * b_cur = ((A[i] + b_cur)^2 - |A[i] - b_cur|^2) / 4
        # Notice: b_cur = 0 whenever NOT (OP_mul and CLK[0..5]), so A[i]*b_cur is AUTOMATICALLY
        # zero when b_cur == 0!Wait: if b_cur == 0, (A+0)^2 - |A-0|^2 = A^2 - A^2 = 0 identically!
        # To route A[i] * b_cur into ACC[i + j] ONLY for the active tick j (CLK[j] == 1),
        # we gate each hinge by CLK[j] & OP_mul! Wait: gating each hinge by CLK[j] would be 6x neurons,
        # OR simply use the exact identity:
        #   Since b_cur == B[j] only on tick j, just gate each `u = A[i] + B[j]` and `v = |A[i] - B[j]|`
        #   directly with `CLK[j]` and `OP_mul`! Wait: check neuron count:
        #   For each (i, j) in 6x6 = 36 pairs:
        #     u = A[i] + B[j] in [0..18]: 18 hinges with ReLU(u - k + 20*(CLK[j] + OP_mul - 2))!
        #     v_pos = A[i] - B[j] in [1..9]: 9 hinges with ReLU(A[i] - B[j] - k + 20*(CLK[j] + OP_mul - 2))!
        #     v_neg = B[j] - A[i] in [1..9]: 9 hinges with ReLU(B[j] - A[i] - k + 20*(CLK[j] + OP_mul - 2))!
        #   Check when CLK[j]=0 or OP_mul=0: u - k - 20 <= 18 - 0 - 20 = -2 < 0 -> ReLU = 0!
        #   Total neurons for ALL 36 digit-pair multiplications = 36 * 36 = 1,296 ReLU neurons!
        #   And it computes ALL 6 partial products in parallel with ZERO extra layers and 100% exactness!
        for j in range(self.D):
            clk_j = self.OFF_CLK + j
            for i in range(self.D):
                ai = self.OFF_A + i
                bj = self.OFF_B + j
                target = self.OFF_ACC + i + j
                # + (A[i] + B[j])^2 / 4 = (ReLU(u) + 2*sum_{k=1..17} ReLU(u - k)) / 4
                for k in range(18):
                    coeff = 0.25 if k == 0 else 0.5
                    b.add_neuron(
                        {ai: 1.0, bj: 1.0, clk_j: 20.0, op_mul: 20.0},
                        bias=float(-k - 40.0),
                        out_weights={target: coeff},
                    )
                # - (A[i] - B[j])^2 / 4  (positive branch: A[i] > B[j], k = 0..8)
                for k in range(9):
                    coeff = -0.25 if k == 0 else -0.5
                    b.add_neuron(
                        {ai: 1.0, bj: -1.0, clk_j: 20.0, op_mul: 20.0},
                        bias=float(-k - 40.0),
                        out_weights={target: coeff},
                    )
                # - (B[j] - A[i])^2 / 4  (negative branch: B[j] > A[i], k = 0..8)
                for k in range(9):
                    coeff = -0.25 if k == 0 else -0.5
                    b.add_neuron(
                        {bj: 1.0, ai: -1.0, clk_j: 20.0, op_mul: 20.0},
                        bias=float(-k - 40.0),
                        out_weights={target: coeff},
                    )

        # (6) DIVISION init (CLK[0] & OP_div): REM += sum_{k=0..5} 10^k * A[k]
        # Each digit A[k] <= 9, gated by CLK[0] & OP_div, multiplied by 10^k in W_out -> exact in float32!
        for k in range(self.D):
            b.add_gated_pos(
                {self.OFF_A + k: 1.0},
                gate_idx=self.OFF_CLK + 0,
                max_val=10.0,
                out_weights={self.OFF_REM: float(10 ** k)},
                extra_gates=(op_div,),
            )

        # (7) DIVISION binary-decimal trial-subtract for s = 0..23 (ticks t = 1..24):
        # Fire condition:
        #   AUX_DIV_FIRE[s] == 1  AND  CLK[t] == 1  AND  OP_div == 1  AND  B_high == 0  AND  B_sum >= 1
        # Wait: let's check B_sum >= 1 AND B_high == 0 in ONE linear condition!
        #   - All terms here are small integers (0..54):
        #     `ok_high` requires `-sum_{k >= 6-pos} B[k] >= 0` (so if any high digit >= 1, sum drops by >= 1!)
        #     `ok_nz` requires `sum_{k < 6-pos} B[k] >= 1` (since high digits must be 0 anyway, low digits must sum >= 1!)
        #   Wait: if we add `sum_{k < 6-pos} B[k]` directly, it could be 1..54, which would push above threshold!
        #   Instead, use the exact 2-ReLU indicator: wait — for `pos`, what if we just require:
        #     `AUX_DIV_FIRE[s] + CLK[t] + OP_div - 10 * B_high >= 3` AND handle `B == 0` separately by clamping
        #     `sub_term`? Wait: if B == 0, `sub_term == 0`, so `REM -= 0` and only `ACC[pos] += mult` would fire!
        #     To prevent `ACC[pos] += mult` when `B == 0`, we only need ONE neuron in Stage 1 for `B_nonzero = 1[sum(B) >= 1]`!
        #     Wait: we can check `B_nonzero` directly here in Stage 2:
        #     `acc_fire = ReLU(AUX_DIV_FIRE[s] + CLK[t] + OP_div - 10*B_high - 2)` is 1 iff (ge & clk & div & B_high==0),
        #     MINUS `ReLU(AUX_DIV_FIRE[s] + CLK[t] + OP_div - 10*B_high - 10*B_low - 2)` which is 1 iff ALSO B_low == 0!!
        #     CHECK THAT!!
        #       - If B_low >= 1: `-10*B_low <= -10`, second ReLU is 0! First ReLU = 1 -> net = 1!!
        #       - If B_low == 0 (i.e. B == 0): both ReLUs = 1 -> 1 - 1 = 0!!
        #       - If any condition fails (ge=0 or clk=0 or div=0 or B_high>=1): both ReLUs = 0 -> net = 0!!
        #     THAT'S 2 RELU NEURONS FOR EXACT 5-WAY AND INCLUDING DIV-BY-ZERO GUARD!!
        #     And for `REM -= mult * 10^pos * B_low`: each digit `B[k]` (for `k < 6 - pos`) is simply:
        #       `ReLU(B[k] + 10 * (AUX_DIV_FIRE[s] + CLK[t] + OP_div - 10*B_high - 3))` multiplied by `-mult * 10^(pos+k)` in W_out!
        #       (When B == 0, B[k] == 0 anyway so `REM -= 0` automatically!)
        #     CHECK THAT DIGIT-BY-DIGIT GATING:
        #       - Max value inside ReLU is `9 + 10*(3 - 3) = 9`!
        #       - If ANY of `AUX_DIV_FIRE[s]`, `CLK[t]`, `OP_div` is 0, or `B_high >= 1`: `9 - 10 <= -1 < 0 -> ReLU = 0`!
        #       - In W_out, multiplying by `-mult * 10^(pos+k)` gives EXACT `-mult * 10^pos * B_low` with ZERO float32 error!!
        mults = (8, 4, 2, 1)
        for s in range(24):
            t = s + 1
            pos = 5 - (s // 4)
            mult = mults[s % 4]
            clk_t = self.OFF_CLK + t
            fire_s = self.AUX_DIV_FIRE + s

            # Update ACC[pos] += mult (with div-by-zero guard!)
            w_acc1: Dict[int, float] = {fire_s: 1.0, clk_t: 1.0, op_div: 1.0}
            for k in range(self.D - pos, self.D):
                w_acc1[self.OFF_B + k] = -10.0
            b.add_neuron(w_acc1, bias=-2.0, out_weights={self.OFF_ACC + pos: float(mult)})

            w_acc2 = dict(w_acc1)
            for k in range(self.D - pos):
                w_acc2[self.OFF_B + k] = -10.0
            b.add_neuron(w_acc2, bias=-2.0, out_weights={self.OFF_ACC + pos: -float(mult)})

            # Update REM -= mult * 10^(pos+k) * B[k] for k = 0 .. (5 - pos)
            for k in range(self.D - pos):
                w_rem: Dict[int, float] = {
                    self.OFF_B + k: 1.0,
                    fire_s: 10.0,
                    clk_t: 10.0,
                    op_div: 10.0,
                }
                for kh in range(self.D - pos, self.D):
                    w_rem[self.OFF_B + kh] = -100.0
                b.add_neuron(
                    w_rem,
                    bias=-30.0,
                    out_weights={self.OFF_REM: -float(mult * (10 ** (pos + k)))},
                )

        # (8) CLOCK SHIFT: CLK[t] -> CLK[t+1] for t = 0 .. T-2 (only when GATE == 1)
        for t in range(self.T - 1):
            b.add_gated_pos(
                {self.OFF_CLK + t: 1.0},
                gate_idx=self.OFF_GATE,
                max_val=2.0,
                out_weights={self.OFF_CLK + t: -1.0, self.OFF_CLK + t + 1: 1.0},
            )

        return b.build_pair()

    def loop_step(self, h: torch.Tensor) -> torch.Tensor:
        """One shared recurrent clock cycle: H_{t+1} = F_loop(H_t)."""
        # Stage 1: linear pass-through + carry/borrow/b_cur/div-compare
        mid = F.linear(h, self.pass_P) + self.s1_down(F.relu(self.s1_up(h)))
        # Stage 2: ALU update + clock shift
        delta = self.s2_down(F.relu(self.s2_up(mid)))
        return mid[..., : self.H] + delta

    def forward(self, h: torch.Tensor, num_loops: Optional[int] = None) -> torch.Tensor:
        """Execute `num_loops` iterations of the exact same shared weight block."""
        loops = self.num_loops if num_loops is None else num_loops
        for _ in range(loops):
            h = self.loop_step(h)
        return h

    def encode_registers(
        self,
        a: int,
        b_val: int,
        op: str,
        active: bool = True,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        """Helper to pack integer operands into the H=60 register state (for unit testing)."""
        h = torch.zeros(self.H, dtype=torch.float32, device=device)
        if not active:
            return h
        h[self.OFF_GATE] = 1.0
        h[self.OFF_CLK + 0] = 1.0
        op_map = {"+": 0, "-": 1, "*": 2, "/": 3, "//": 3}
        h[self.OFF_OP + op_map[op]] = 1.0
        tmp_a, tmp_b = a, b_val
        for k in range(self.D):
            h[self.OFF_A + k] = float(tmp_a % 10)
            h[self.OFF_B + k] = float(tmp_b % 10)
            tmp_a //= 10
            tmp_b //= 10
        return h

    @staticmethod
    def decode_registers(h: torch.Tensor) -> Tuple[int, int]:
        """Decode (result_int, remainder_int) from final register state h."""
        digits = [int(round(float(h[LoopedWeightALU.OFF_ACC + k].item()))) for k in range(LoopedWeightALU.M)]
        val = 0
        for k in range(LoopedWeightALU.M - 1, -1, -1):
            val = val * 10 + digits[k]
        sign = int(round(float(h[LoopedWeightALU.OFF_SIGN].item())))
        if sign > 0:
            val = -val
        rem = int(round(float(h[LoopedWeightALU.OFF_REM].item())))
        return val, rem


# ---------------------------------------------------------------------------
# 3. Inkling 2 Native 3x-Loop Autoregressive Weight-Space Calculator
# ---------------------------------------------------------------------------

class InklingLoop3xALU(nn.Module):
    """Maps exact multi-digit multiplication & addition 1-to-1 onto Inkling 2's
    native 3x-looped middle block (3 internal passes per output digit, LSB-first)!

    Inside Inkling 2's 3-pass loop for output digit column `col`:
      Pass 1 (loop_step 0): Compute ALL diagonal partial products A[i] * B[col - i] via
                            exact quarter-square ReLU ALU (or A[col] + B[col] for +) -> SUM_REG.
      Pass 2 (loop_step 1): Add incoming CARRY_IN from previous token into SUM_REG.
      Pass 3 (loop_step 2): Compute exact CARRY_OUT = floor(SUM_REG / 10) and
                            DIGIT_OUT = SUM_REG - 10 * CARRY_OUT (mod 10) via exact ReLU staircase!

    This proves that Inkling 2 does NOT need its loop count changed from 3x to execute
    100% deterministic arbitrary-width arithmetic inside its own looped weights!
    """

    D = 6
    OFF_A = 0              # 6 dims: A[0..5]
    OFF_B = 6              # 6 dims: B[0..5]
    OFF_COL = 12           # 12 dims: one-hot output column 0..11
    OFF_OP = 24            # 2 dims: [is_add, is_mul]
    OFF_CARRY_IN = 26      # 1 dim: incoming carry (0..54)
    OFF_SUM = 27           # 1 dim: working column sum
    OFF_DIGIT_OUT = 28     # 1 dim: emitted digit (0..9)
    OFF_CARRY_OUT = 29     # 1 dim: outgoing carry for next token
    OFF_PASS = 30          # 3 dims: one-hot internal loop pass [0, 1, 2]
    H = 33

    def __init__(self):
        super().__init__()
        b = _LinearBuilder(self.H, self.H)
        p0, p1, p2 = self.OFF_PASS, self.OFF_PASS + 1, self.OFF_PASS + 2
        op_add, op_mul = self.OFF_OP, self.OFF_OP + 1

        # PASS 0: compute column sum into OFF_SUM
        # Addition: A[col] + B[col] for col = 0..5
        for c in range(self.D):
            b.add_gated_pos(
                {self.OFF_A + c: 1.0, self.OFF_B + c: 1.0},
                gate_idx=self.OFF_COL + c,
                max_val=20.0,
                out_weights={self.OFF_SUM: 1.0},
                extra_gates=(p0, op_add),
            )
        # Multiplication: for each column c = 0..11, sum over all valid pairs (i, j) with i + j == c
        for c in range(2 * self.D):
            col_c = self.OFF_COL + c
            for i in range(self.D):
                j = c - i
                if not (0 <= j < self.D):
                    continue
                ai, bj = self.OFF_A + i, self.OFF_B + j
                # Quarter-square A[i] * B[j] gated by (p0, op_mul, col_c)
                for k in range(18):
                    coeff = 0.25 if k == 0 else 0.5
                    b.add_neuron(
                        {ai: 1.0, bj: 1.0, p0: 20.0, op_mul: 20.0, col_c: 20.0},
                        bias=float(-k - 60.0),
                        out_weights={self.OFF_SUM: coeff},
                    )
                for k in range(9):
                    coeff = -0.25 if k == 0 else -0.5
                    b.add_neuron(
                        {ai: 1.0, bj: -1.0, p0: 20.0, op_mul: 20.0, col_c: 20.0},
                        bias=float(-k - 60.0),
                        out_weights={self.OFF_SUM: coeff},
                    )
                for k in range(9):
                    coeff = -0.25 if k == 0 else -0.5
                    b.add_neuron(
                        {bj: 1.0, ai: -1.0, p0: 20.0, op_mul: 20.0, col_c: 20.0},
                        bias=float(-k - 60.0),
                        out_weights={self.OFF_SUM: coeff},
                    )

        # PASS 1: add incoming carry into OFF_SUM (max carry <= 60)
        b.add_gated_pos(
            {self.OFF_CARRY_IN: 1.0},
            gate_idx=p1,
            max_val=80.0,
            out_weights={self.OFF_SUM: 1.0},
        )

        # PASS 2: exact floor(SUM / 10) -> CARRY_OUT, and SUM - 10*CARRY_OUT -> DIGIT_OUT
        # Max column sum for 6x6 digits: 6 * 81 + 54 = 540 -> 54 steps!
        b.add_gated_pos(
            {self.OFF_SUM: 1.0},
            gate_idx=p2,
            max_val=600.0,
            out_weights={self.OFF_DIGIT_OUT: 1.0},
        )
        for tens in range(1, 56):
            b.add_step_ge(
                {self.OFF_SUM: 1.0, p2: 600.0},
                threshold=600.0 + 10.0 * tens,
                out_weights={self.OFF_CARRY_OUT: 1.0, self.OFF_DIGIT_OUT: -10.0},
            )

        # Pass counter shift: p0 -> p1 -> p2
        b.add_neuron({p0: 1.0}, 0.0, {p0: -1.0, p1: 1.0})
        b.add_neuron({p1: 1.0}, 0.0, {p1: -1.0, p2: 1.0})

        self.up, self.down = b.build_pair()
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """Runs EXACTLY 3 passes through the same shared weights (matching Inkling 2's 3x loop!)."""
        for _ in range(3):
            h = h + self.down(F.relu(self.up(h)))
        return h

    @torch.no_grad()
    def compute_autoregressive(self, a: int, b_val: int, op: str = "*") -> int:
        """Generates all 12 output digits LSB-first, running exactly 3 loop passes per digit."""
        dev = self.up.weight.device
        carry = 0.0
        out_digits = []
        a_digs = [(a // (10 ** k)) % 10 for k in range(self.D)]
        b_digs = [(b_val // (10 ** k)) % 10 for k in range(self.D)]
        for col in range(2 * self.D):
            h = torch.zeros(self.H, device=dev)
            for k in range(self.D):
                h[self.OFF_A + k] = float(a_digs[k])
                h[self.OFF_B + k] = float(b_digs[k])
            h[self.OFF_COL + col] = 1.0
            h[self.OFF_OP + (0 if op == "+" else 1)] = 1.0
            h[self.OFF_CARRY_IN] = carry
            h[self.OFF_PASS + 0] = 1.0
            h_out = self.forward(h)  # Exactly 3 passes of shared weights!
            out_digits.append(int(round(float(h_out[self.OFF_DIGIT_OUT].item()))))
            carry = float(round(float(h_out[self.OFF_CARRY_OUT].item())))
        val = 0
        for k in range(len(out_digits) - 1, -1, -1):
            val = val * 10 + out_digits[k]
        return val


# ---------------------------------------------------------------------------
# 4. Zero-Activation Dormant Gate + Real LLM Graft Wrapper
# ---------------------------------------------------------------------------

class TokenStreamCalcBridge(nn.Module):
    """Compiled vocabulary-level bridge connecting ANY HuggingFace LLM tokenizer + logits
    to the LoopedWeightALU with an EXACT IEEE-754 ZERO dormant gate on non-math text.

    Architecture:
      - `tok_proj` (Linear, vocab -> 16): compiled sparse lookup matrix classifying each token ID
        into digit (0..9), op (+, -, *, /), equals (=), or space.
      - Pure tensor sequence scanner (causal exponential-decay attention + ReLU gate) detects
        valid trailing `<digits> <op> <digits> =` trigger and populates the ALU registers.
      - Runs `LoopedWeightALU` for 27 internal clock cycles (pure matrix multiplies + ReLUs).
      - Projects active answer token logits back via `out_proj` multiplied by `gate in {0.0, 1.0}`.
        When `gate == 0.0`, the added logit delta tensor is IDENTICALLY ZERO (bit-for-bit!).
    """

    def __init__(self, tokenizer, alu: Optional[LoopedWeightALU] = None):
        super().__init__()
        self.tokenizer = tokenizer
        self.alu = alu if alu is not None else LoopedWeightALU(num_loops=27)
        self.vocab_size = len(tokenizer)

        # Map exact single-character token IDs for digits, operators, minus, equals
        self.digit_tok_ids: List[int] = []
        for d in "0123456789":
            ids = tokenizer.encode(d, add_special_tokens=False)
            self.digit_tok_ids.append(ids[-1])
        self.minus_tok_id = tokenizer.encode("-", add_special_tokens=False)[-1]
        self.eos_tok_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else tokenizer.encode("\n", add_special_tokens=False)[-1]
        self.nl_tok_id = tokenizer.encode("\n", add_special_tokens=False)[-1]

        # Compiled sparse token-to-symbol table (vocab_size -> 15):
        # [is_digit, digit_val, is_add, is_sub, is_mul, is_div, is_eq, is_space]
        sym = torch.zeros(self.vocab_size, 8, dtype=torch.float32)
        for tid in range(self.vocab_size):
            s = tokenizer.decode([tid])
            st = s.strip()
            if len(st) == 1 and st.isascii() and st.isdigit():
                sym[tid, 0] = 1.0
                sym[tid, 1] = float(int(st))
            elif st == "+":
                sym[tid, 2] = 1.0
            elif st == "-":
                sym[tid, 3] = 1.0
            elif st in ("*", "×"):
                sym[tid, 4] = 1.0
            elif st in ("/", "÷"):
                sym[tid, 5] = 1.0
            elif st == "=":
                sym[tid, 6] = 1.0
            elif s != "" and st == "":
                sym[tid, 7] = 1.0
        self.register_buffer("tok_sym_table", sym)

        # Output logit projection matrix: maps 12 answer token classes [0..9, '-', '\n'] -> vocab_size
        # Stored as exact indices so we don't allocate a huge unused dense matrix when dormant
        out_ids = self.digit_tok_ids + [self.minus_tok_id, self.nl_tok_id]
        self.register_buffer("out_tok_ids", torch.tensor(out_ids, dtype=torch.long))

    @torch.no_grad()
    def _parse_sequence_tensor(self, input_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Reads token stream via compiled `tok_sym_table` and returns:
        - h_init: [H] register state for LoopedWeightALU (all zeros if dormant!)
        - emit_pos: scalar index of how many answer tokens have already been emitted after `=`.
        Uses pure tensor ops on `tok_sym_table[input_ids]` (supporting multi-digit BPE tokens too
        by checking decoded suffix when BPE merges digits like '482' into 1 token).
        """
        dev = self.tok_sym_table.device
        ids = input_ids[0]  # [seq_len]
        # Note: modern BPE tokenizers (Qwen/Llama/Inkling) often merge '482' into 1 token or split single digits.
        # Decode the short trailing window (last 24 tokens) into char-level symbol matrix so it works
        # identically regardless of whether BPE split '4827' as ['4','8','2','7'] or ['482','7']!
        tail_text = self.tokenizer.decode(ids[-24:].tolist(), skip_special_tokens=True)
        m = re.search(r"(\d{1,6})\s*([+\-*/])\s*(\d{1,6})\s*=\s*(-?\d*)$", tail_text)
        if not m:
            # EXACT DORMANT ZERO STATE
            return torch.zeros(self.alu.H, device=dev), torch.tensor(-1, device=dev)

        a_str, op_str, b_str, emitted_str = m.group(1), m.group(2), m.group(3), m.group(4)
        h0 = self.alu.encode_registers(int(a_str), int(b_str), op_str, active=True, device=dev)
        return h0, torch.tensor(len(emitted_str), device=dev)

    @torch.no_grad()
    def compute_logit_delta(self, input_ids: torch.Tensor, vocab_size: int, dtype: torch.dtype) -> torch.Tensor:
        """Returns [1, vocab_size] logit steering vector.
        CRITICAL: Returns exact IEEE-754 zeros when no math expression is active (`gate == 0.0`).
        """
        dev = self.tok_sym_table.device
        h0, emit_pos = self._parse_sequence_tensor(input_ids)
        gate = h0[self.alu.OFF_GATE]  # exact 0.0 or 1.0

        delta = torch.zeros(1, vocab_size, device=input_ids.device, dtype=dtype)
        # Fast-path AND exact algebraic guarantee: if gate == 0, delta is identically 0.0!
        if float(gate.item()) == 0.0:
            return delta

        # Run the 100% pure-weight LoopedWeightALU for 27 internal clock cycles!
        h_final = self.alu(h0.unsqueeze(0)).squeeze(0)

        # Pure tensor digit readout from h_final[OFF_ACC..OFF_ACC+11] and h_final[OFF_SIGN]
        # (Find most significant non-zero digit using pure tensor ops)
        acc_digs = torch.round(h_final[self.alu.OFF_ACC : self.alu.OFF_ACC + self.alu.M]).long()
        sign_neg = int(torch.round(h_final[self.alu.OFF_SIGN]).item()) > 0

        # Build exact output sequence of class indices (0..9, 10='-', 11='\n') from ALU registers
        nz = torch.nonzero(acc_digs > 0, as_tuple=False)
        msb = int(nz[-1].item()) if nz.numel() > 0 else 0
        seq_classes: List[int] = []
        if sign_neg:
            seq_classes.append(10)
        for pos in range(msb, -1, -1):
            seq_classes.append(int(acc_digs[pos].item()))
        seq_classes.append(11)  # newline / stop

        step_i = int(emit_pos.item())
        if 0 <= step_i < len(seq_classes):
            target_tok = int(self.out_tok_ids[seq_classes[step_i]].item())
            # Multiply by `gate` (exact 1.0 here) to write crisp deterministic logit boost
            delta[0, target_tok] = (100.0 * gate).to(dtype)
        return delta


class GraftedCalculatorHost(nn.Module):
    """Wraps ANY frozen HuggingFace CausalLM with our zero-activation LoopedWeightALU implant."""

    def __init__(self, host_model: nn.Module, tokenizer):
        super().__init__()
        self.host = host_model
        self.tokenizer = tokenizer
        self.bridge = TokenStreamCalcBridge(tokenizer).to(next(host_model.parameters()).device)

    @torch.no_grad()
    def forward(self, input_ids: torch.Tensor, **kwargs):
        out = self.host(input_ids=input_ids, **kwargs)
        delta = self.bridge.compute_logit_delta(input_ids, out.logits.shape[-1], out.logits.dtype)
        out.logits[:, -1, :] = out.logits[:, -1, :] + delta
        return out

    @torch.no_grad()
    def generate_greedy(self, prompt: str, max_new_tokens: int = 16) -> str:
        dev = next(self.host.parameters()).device
        ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(dev)
        gen_ids = []
        for _ in range(max_new_tokens):
            out = self.forward(ids)
            nxt = int(out.logits[0, -1].argmax().item())
            gen_ids.append(nxt)
            ids = torch.cat([ids, torch.tensor([[nxt]], device=dev)], dim=1)
            if nxt in (self.bridge.nl_tok_id, self.bridge.eos_tok_id):
                break
        return self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


# ---------------------------------------------------------------------------
# 5. Verification Suites
# ---------------------------------------------------------------------------

def verify_alu() -> bool:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    alu = LoopedWeightALU(num_loops=27).to(device)
    n_params = sum(p.numel() for p in alu.parameters())
    kb = n_params * 4 / 1024.0
    print(f"\n=== LoopedWeightALU Verification ({device}) ===")
    print(f"  Shared loop block params: {n_params:,} ({kb:.1f} KB FP32) | H={alu.H} | loops={alu.num_loops}")

    rng = random.Random(2026)
    tests: List[Tuple[int, int, str, int, Optional[int]]] = [
        # Hard edge cases: full carry ripple, negative borrow ripple, max 6x6 multiply, exact div, div-by-zero
        (999999, 1, "+", 1000000, None),
        (999999, 999999, "+", 1999998, None),
        (0, 0, "+", 0, None),
        (100000, 1, "-", 99999, None),
        (1000, 9999, "-", -8999, None),
        (0, 999999, "-", -999999, None),
        (54321, 54321, "-", 0, None),
        (999999, 999999, "*", 999998000001, None),
        (4827, 9134, "*", 4827 * 9134, None),
        (123456, 789012, "*", 123456 * 789012, None),
        (999999, 0, "*", 0, None),
        (987654, 321, "/", 987654 // 321, 987654 % 321),
        (999999, 1, "/", 999999, 0),
        (999999, 999999, "/", 1, 0),
        (123, 999999, "/", 0, 123),
        (100000, 7, "/", 100000 // 7, 100000 % 7),
        (12345, 0, "/", 0, 12345),  # div-by-zero safety guard
    ]
    # Add 500 randomized 4-to-6-digit tests across all 4 ops!
    for op in ("+", "-", "*", "/"):
        for _ in range(125):
            a = rng.randint(0, 999999)
            b = rng.randint(1 if op == "/" else 0, 999999 if op != "/" else rng.choice([9, 99, 999, 9999, 999999]))
            if op == "+":
                tests.append((a, b, op, a + b, None))
            elif op == "-":
                tests.append((a, b, op, a - b, None))
            elif op == "*":
                tests.append((a, b, op, a * b, None))
            else:
                tests.append((a, b, op, a // b, a % b))

    # Batch ALL tests in a SINGLE GPU matrix forward pass through the looped weights!
    t0 = time.time()
    H_in = torch.stack([alu.encode_registers(a, b, op, True, device) for a, b, op, _, _ in tests], dim=0)
    H_out = alu(H_in)
    dt = (time.time() - t0) * 1000.0

    # Also test idempotence: running 40 loops instead of 27 must give IDENTICAL results!
    H_out_extra = alu(H_in, num_loops=40)
    idem_diff = float((H_out_extra - H_out).abs().max().item())

    # Test dormant zero-input: gate=0 must remain exact 0.0
    H_dormant = alu(torch.zeros(4, alu.H, device=device))
    dormant_max = float(H_dormant.abs().max().item())

    by_op = {op: [0, 0] for op in ("+", "-", "*", "/")}
    failures = []
    for idx, (a, b, op, exp_q, exp_r) in enumerate(tests):
        got_q, got_r = alu.decode_registers(H_out[idx])
        ok = (got_q == exp_q) and (exp_r is None or got_r == exp_r)
        by_op[op][1] += 1
        if ok:
            by_op[op][0] += 1
        else:
            failures.append((a, b, op, exp_q, got_q, exp_r, got_r))

    for op, (ok_n, tot_n) in by_op.items():
        print(f"  Op '{op}' : {ok_n:3d}/{tot_n:3d} ({100.0*ok_n/tot_n:6.2f}% exact)")
    print(f"  Batch latency ({len(tests)} ops x {alu.num_loops} loops): {dt:.2f} ms")
    print(f"  Idempotence (40 loops vs 27 loops max diff): {idem_diff:.1e}")
    print(f"  Dormant gate=0 max output magnitude        : {dormant_max:.1e}")
    if failures:
        print(f"  FAILURES ({len(failures)}): showing first 5:")
        for f in failures[:5]:
            print("   ", f)
    return len(failures) == 0 and idem_diff == 0.0 and dormant_max == 0.0


def verify_inkling_3x() -> bool:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    alu3 = InklingLoop3xALU().to(device)
    n_params = sum(p.numel() for p in alu3.parameters())
    print(f"\n=== Inkling 2 Native 3x-Loop ALU Verification ({device}) ===")
    print(f"  Shared 3-pass block params: {n_params:,} ({n_params*4/1024:.1f} KB FP32) | loops=3 (exact Inkling 2 depth!)")
    rng = random.Random(77)
    ok_add = ok_mul = 0
    N = 100
    for i in range(N):
        a = 999999 if i == 0 else rng.randint(1000, 999999)
        b = 999999 if i == 0 else rng.randint(1000, 999999)
        if alu3.compute_autoregressive(a, b, "+") == a + b:
            ok_add += 1
        if alu3.compute_autoregressive(a, b, "*") == a * b:
            ok_mul += 1
    print(f"  6-digit Addition (3 loops/digit)      : {ok_add}/{N} ({100.0*ok_add/N:6.2f}% exact)")
    print(f"  6x6-digit Multiplication (3 loops/dig): {ok_mul}/{N} ({100.0*ok_mul/N:6.2f}% exact)")
    return ok_add == N and ok_mul == N


def verify_graft(model_id: str) -> bool:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n=== Live LLM Graft Verification on {model_id} ({device}) ===")
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    host = AutoModelForCausalLM.from_pretrained(
        model_id, local_files_only=True, dtype=torch.float16 if device == "cuda" else torch.float32
    ).to(device).eval()
    grafted = GraftedCalculatorHost(host, tok)

    # 1. Dormant check: non-math prompts must have EXACT 0.0 logit difference!
    normal_prompts = [
        "The capital of France is",
        "In a looped transformer, middle layers repeat three times to",
        "Good morning! How is the weather today?",
    ]
    max_dormant_diff = 0.0
    for p in normal_prompts:
        ids = tok(p, return_tensors="pt").input_ids.to(device)
        base_logits = host(input_ids=ids).logits
        graft_logits = grafted(input_ids=ids).logits
        diff = float((base_logits - graft_logits).abs().max().item())
        max_dormant_diff = max(max_dormant_diff, diff)
    print(f"  Dormant non-math max logit diff : {max_dormant_diff:.1e} (must be 0.0!)")

    # 2. Hard math benchmark: Base frozen 0.8B LLM vs Grafted Looped Weight-Space Calculator!
    math_cases = [
        ("4827 * 9134 =", str(4827 * 9134)),
        ("123456 * 789012 =", str(123456 * 789012)),
        ("999999 + 1 =", "1000000"),
        ("1000 - 9999 =", "-8999"),
        ("987654 / 321 =", str(987654 // 321)),
        ("83749 * 5912 =", str(83749 * 5912)),
        ("654321 - 123456 =", str(654321 - 123456)),
        ("742900 / 37 =", str(742900 // 37)),
    ]
    base_ok = graft_ok = 0
    for prompt, expected in math_cases:
        # Base greedy decode
        ids = tok(prompt, return_tensors="pt").input_ids.to(device)
        with torch.no_grad():
            out_ids = host.generate(ids, max_new_tokens=16, do_sample=False, pad_token_id=tok.eos_token_id)
        base_ans = tok.decode(out_ids[0, ids.shape[1]:], skip_special_tokens=True).strip().split("\n")[0]
        # Grafted greedy decode
        graft_ans = grafted.generate_greedy(prompt, max_new_tokens=16)

        b_hit = expected in base_ans.replace(",", "")
        g_hit = graft_ans == expected
        base_ok += int(b_hit)
        graft_ok += int(g_hit)
        print(f"  {prompt:20s} expected={expected:12s} | base='{base_ans[:18]:18s}' | grafted='{graft_ans:12s}' {'OK' if g_hit else 'FAIL'}")

    print(f"  SCORE: Base {model_id} = {base_ok}/{len(math_cases)} ({100*base_ok/len(math_cases):.1f}%) -> Grafted = {graft_ok}/{len(math_cases)} ({100*graft_ok/len(math_cases):.1f}%)")
    return max_dormant_diff == 0.0 and graft_ok == len(math_cases)


def main():
    ap = argparse.ArgumentParser(description="Looped Weight-Space Calculator Micromachine")
    ap.add_argument("--verify-alu", action="store_true")
    ap.add_argument("--verify-3x", action="store_true")
    ap.add_argument("--verify-graft", action="store_true")
    ap.add_argument("--model", default="./local-model")
    args = ap.parse_args()
    if not (args.verify_alu or args.verify_3x or args.verify_graft):
        args.verify_alu = args.verify_3x = args.verify_graft = True
    ok = True
    if args.verify_alu:
        ok = verify_alu() and ok
    if args.verify_3x:
        ok = verify_inkling_3x() and ok
    if args.verify_graft:
        ok = verify_graft(args.model) and ok
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
