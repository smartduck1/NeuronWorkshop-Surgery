"""Construct an arithmetic circuit and inject its results into a compatible hidden state."""

from __future__ import annotations


import re


from typing import Dict, List, Optional, Tuple

import torch

import torch.nn as nn

import torch.nn.functional as F


class _LinearBuilder:
    """Accumulates exact analytical neurons (row of W, bias b, column of W_out) cleanly."""

    def __init__(self, in_dim: int, out_dim: int):
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.rows_w1: List[Dict[int, float]] = []
        self.rows_b1: List[float] = []
        self.cols_w2: List[Dict[int, float]] = []

    def add_neuron(
        self, in_weights: Dict[int, float], bias: float, out_weights: Dict[int, float]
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
        return (l1, l2)


class LoopedWeightALU(nn.Module):
    """Exact 6-digit multi-op arithmetic CPU compiled into ONE shared looped MLP block.

    forward(h) executes PURE matrix multiplications & ReLUs in a fixed loop:
        for _ in range(self.num_loops):
            h = h + self.stage2(F.relu(self.mid_up(h_mid))) ...
    Zero Python arithmetic or branching on tensor values!
    """

    D = 6
    M = 12
    T = 28
    OFF_A = 0
    OFF_B = 6
    OFF_ACC = 12
    OFF_REM = 24
    OFF_GUARD = 25
    OFF_OP = 26
    OFF_SIGN = 30
    OFF_GATE = 31
    OFF_CLK = 32
    H = 32 + 28
    AUX_BCUR = H
    AUX_DIV_FIRE = H + 1
    AUX_SUB_FLIP = H + 25
    MID_DIM = H + 26

    def __init__(self, num_loops: int = 27):
        super().__init__()
        self.num_loops = num_loops
        s1_in, s1_out = self._compile_stage1()
        s2_in, s2_out = self._compile_stage2()
        self.s1_up = s1_in
        self.s1_down = s1_out
        self.s2_up = s2_in
        self.s2_down = s2_out
        self.register_buffer("pass_P", torch.zeros(self.MID_DIM, self.H))
        self.pass_P[: self.H, : self.H] = torch.eye(self.H)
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
        op_add, op_sub, op_mul, op_div = (
            self.OFF_OP,
            self.OFF_OP + 1,
            self.OFF_OP + 2,
            self.OFF_OP + 3,
        )
        for k in range(self.M - 1):
            acc_k = self.OFF_ACC + k
            acc_next = self.OFF_ACC + k + 1
            for tens in range(1, 11):
                thr = 10.0 * tens
                b.add_step_ge(
                    {acc_k: 1.0, op_add: 120.0, op_mul: 120.0},
                    threshold=thr + 120.0,
                    out_weights={acc_k: -10.0, acc_next: 1.0},
                )
        for k in range(self.D):
            acc_k = self.OFF_ACC + k
            next_slot = self.OFF_ACC + k + 1 if k < self.D - 1 else self.OFF_GUARD
            b.add_step_ge(
                {acc_k: -1.0, op_sub: 20.0},
                threshold=21.0,
                out_weights={acc_k: 10.0, next_slot: -1.0},
            )
        for j in range(self.D):
            b.add_gated_pos(
                {self.OFF_B + j: 1.0},
                gate_idx=self.OFF_CLK + j,
                max_val=10.0,
                out_weights={self.AUX_BCUR: 1.0},
                extra_gates=(op_mul,),
            )
        b.add_step_ge(
            {self.OFF_CLK + 7: 1.0, op_sub: 1.0, self.OFF_GUARD: -1.0},
            threshold=3.0,
            out_weights={self.AUX_SUB_FLIP: 1.0},
        )
        mults = (8, 4, 2, 1)
        for s in range(24):
            pos = 5 - s // 4
            mult = mults[s % 4]
            w_cmp: Dict[int, float] = {self.OFF_REM: 1.0}
            for k in range(self.D - pos):
                w_cmp[self.OFF_B + k] = -float(mult * 10 ** (pos + k))
            b.add_neuron(w_cmp, 1.0, {self.AUX_DIV_FIRE + s: 1.0})
            b.add_neuron(w_cmp, 0.0, {self.AUX_DIV_FIRE + s: -1.0})
        return b.build_pair()

    def _compile_stage2(self) -> Tuple[nn.Linear, nn.Linear]:
        """Stage 2 inside each loop tick: computes exact delta_h applied to h."""
        b = _LinearBuilder(self.MID_DIM, self.H)
        op_add, op_sub, op_mul, op_div = (
            self.OFF_OP,
            self.OFF_OP + 1,
            self.OFF_OP + 2,
            self.OFF_OP + 3,
        )
        for k in range(self.D):
            b.add_gated_pos(
                {self.OFF_A + k: 1.0, self.OFF_B + k: 1.0},
                gate_idx=self.OFF_CLK + 0,
                max_val=20.0,
                out_weights={self.OFF_ACC + k: 1.0},
                extra_gates=(op_add,),
            )
        for k in range(self.D):
            b.add_gated_signed(
                {self.OFF_A + k: 1.0, self.OFF_B + k: -1.0},
                gate_idx=self.OFF_CLK + 0,
                max_abs=12.0,
                out_weights={self.OFF_ACC + k: 1.0},
                extra_gates=(op_sub,),
            )
        b.add_neuron({self.AUX_SUB_FLIP: 1.0}, 0.0, {self.OFF_SIGN: 1.0, self.OFF_GUARD: 1.0})
        for k in range(self.D):
            b.add_gated_signed(
                {self.OFF_B + k: 1.0, self.OFF_A + k: -1.0, self.OFF_ACC + k: -1.0},
                gate_idx=self.AUX_SUB_FLIP,
                max_abs=130.0,
                out_weights={self.OFF_ACC + k: 1.0},
            )
        for j in range(self.D):
            clk_j = self.OFF_CLK + j
            for i in range(self.D):
                ai = self.OFF_A + i
                bj = self.OFF_B + j
                target = self.OFF_ACC + i + j
                for k in range(18):
                    coeff = 0.25 if k == 0 else 0.5
                    b.add_neuron(
                        {ai: 1.0, bj: 1.0, clk_j: 20.0, op_mul: 20.0},
                        bias=float(-k - 40.0),
                        out_weights={target: coeff},
                    )
                for k in range(9):
                    coeff = -0.25 if k == 0 else -0.5
                    b.add_neuron(
                        {ai: 1.0, bj: -1.0, clk_j: 20.0, op_mul: 20.0},
                        bias=float(-k - 40.0),
                        out_weights={target: coeff},
                    )
                for k in range(9):
                    coeff = -0.25 if k == 0 else -0.5
                    b.add_neuron(
                        {bj: 1.0, ai: -1.0, clk_j: 20.0, op_mul: 20.0},
                        bias=float(-k - 40.0),
                        out_weights={target: coeff},
                    )
        for k in range(self.D):
            b.add_gated_pos(
                {self.OFF_A + k: 1.0},
                gate_idx=self.OFF_CLK + 0,
                max_val=10.0,
                out_weights={self.OFF_REM: float(10**k)},
                extra_gates=(op_div,),
            )
        mults = (8, 4, 2, 1)
        for s in range(24):
            t = s + 1
            pos = 5 - s // 4
            mult = mults[s % 4]
            clk_t = self.OFF_CLK + t
            fire_s = self.AUX_DIV_FIRE + s
            w_acc1: Dict[int, float] = {fire_s: 1.0, clk_t: 1.0, op_div: 1.0}
            for k in range(self.D - pos, self.D):
                w_acc1[self.OFF_B + k] = -10.0
            b.add_neuron(w_acc1, bias=-2.0, out_weights={self.OFF_ACC + pos: float(mult)})
            w_acc2 = dict(w_acc1)
            for k in range(self.D - pos):
                w_acc2[self.OFF_B + k] = -10.0
            b.add_neuron(w_acc2, bias=-2.0, out_weights={self.OFF_ACC + pos: -float(mult)})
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
                    w_rem, bias=-30.0, out_weights={self.OFF_REM: -float(mult * 10 ** (pos + k))}
                )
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
        mid = F.linear(h, self.pass_P) + self.s1_down(F.relu(self.s1_up(h)))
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
        if type(a)is not int or type(b_val)is not int or min(a,b_val)<0 or max(a,b_val)>=10**self.D:
            raise ValueError("Operands must be nonnegative integers within the register width")
        if op not in ("+","-","*","/","//") or (op in ("/","//") and b_val==0):
            raise ValueError("Invalid integer operation")
        h[self.OFF_GATE] = 1.0
        h[self.OFF_CLK + 0] = 1.0
        op_map = {"+": 0, "-": 1, "*": 2, "/": 3, "//": 3}
        h[self.OFF_OP + op_map[op]] = 1.0
        tmp_a, tmp_b = (a, b_val)
        for k in range(self.D):
            h[self.OFF_A + k] = float(tmp_a % 10)
            h[self.OFF_B + k] = float(tmp_b % 10)
            tmp_a //= 10
            tmp_b //= 10
        return h

    @staticmethod
    def decode_registers(h: torch.Tensor) -> Tuple[int, int]:
        """Decode (result_int, remainder_int) from final register state h."""
        digits = [
            int(round(float(h[LoopedWeightALU.OFF_ACC + k].item())))
            for k in range(LoopedWeightALU.M)
        ]
        val = 0
        for k in range(LoopedWeightALU.M - 1, -1, -1):
            val = val * 10 + digits[k]
        sign = int(round(float(h[LoopedWeightALU.OFF_SIGN].item())))
        if sign > 0:
            val = -val
        rem = int(round(float(h[LoopedWeightALU.OFF_REM].item())))
        return (val, rem)


class InklingLoop3xALU(nn.Module):
    """Six-digit addition and multiplication in three recurrent steps per output digit.

    This circuit requires an explicit register representation. Its execution
    alone does not establish that a language model can select those inputs.
    """

    D = 6
    OFF_A = 0
    OFF_B = 6
    OFF_COL = 12
    OFF_OP = 24
    OFF_CARRY_IN = 26
    OFF_SUM = 27
    OFF_DIGIT_OUT = 28
    OFF_CARRY_OUT = 29
    OFF_PASS = 30
    H = 33

    def __init__(self):
        super().__init__()
        b = _LinearBuilder(self.H, self.H)
        p0, p1, p2 = (self.OFF_PASS, self.OFF_PASS + 1, self.OFF_PASS + 2)
        op_add, op_mul = (self.OFF_OP, self.OFF_OP + 1)
        for c in range(self.D):
            b.add_gated_pos(
                {self.OFF_A + c: 1.0, self.OFF_B + c: 1.0},
                gate_idx=self.OFF_COL + c,
                max_val=20.0,
                out_weights={self.OFF_SUM: 1.0},
                extra_gates=(p0, op_add),
            )
        for c in range(2 * self.D):
            col_c = self.OFF_COL + c
            for i in range(self.D):
                j = c - i
                if not 0 <= j < self.D:
                    continue
                ai, bj = (self.OFF_A + i, self.OFF_B + j)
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
        b.add_gated_pos(
            {self.OFF_CARRY_IN: 1.0}, gate_idx=p1, max_val=80.0, out_weights={self.OFF_SUM: 1.0}
        )
        b.add_gated_pos(
            {self.OFF_SUM: 1.0}, gate_idx=p2, max_val=600.0, out_weights={self.OFF_DIGIT_OUT: 1.0}
        )
        for tens in range(1, 56):
            b.add_step_ge(
                {self.OFF_SUM: 1.0, p2: 600.0},
                threshold=600.0 + 10.0 * tens,
                out_weights={self.OFF_CARRY_OUT: 1.0, self.OFF_DIGIT_OUT: -10.0},
            )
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
        if op not in ("+","*") or any(type(x)is not int or not 0<=x<10**self.D for x in (a,b_val)):
            raise ValueError("Use addition or multiplication with two six-digit or smaller nonnegative integers")
        dev = self.up.weight.device
        carry = 0.0
        out_digits = []
        a_digs = [a // 10**k % 10 for k in range(self.D)]
        b_digs = [b_val // 10**k % 10 for k in range(self.D)]
        for col in range(2 * self.D):
            h = torch.zeros(self.H, device=dev)
            for k in range(self.D):
                h[self.OFF_A + k] = float(a_digs[k])
                h[self.OFF_B + k] = float(b_digs[k])
            h[self.OFF_COL + col] = 1.0
            h[self.OFF_OP + (0 if op == "+" else 1)] = 1.0
            h[self.OFF_CARRY_IN] = carry
            h[self.OFF_PASS + 0] = 1.0
            h_out = self.forward(h)
            out_digits.append(int(round(float(h_out[self.OFF_DIGIT_OUT].item()))))
            carry = float(round(float(h_out[self.OFF_CARRY_OUT].item())))
        val = 0
        for k in range(len(out_digits) - 1, -1, -1):
            val = val * 10 + out_digits[k]
        return val


class TokenStreamCalcBridge(nn.Module):
    """Optional host-side parser and logit steering for supported integer prompts.

    Decoding and expression recognition happen in Python. The result is
    computed by the recurrent arithmetic circuit. Each prompt is independent.
    Unsupported, incomplete and conflicting prefixes leave logits unchanged.
    """

    def __init__(self, tokenizer, alu: Optional[LoopedWeightALU] = None):
        super().__init__()
        self.tokenizer = tokenizer
        self.alu = alu if alu is not None else LoopedWeightALU(num_loops=27)
        self.vocab_size = len(tokenizer)
        self.digit_tok_ids: List[int] = []
        for d in "0123456789":
            ids = tokenizer.encode(d, add_special_tokens=False)
            self.digit_tok_ids.append(ids[-1])
        self.minus_tok_id = tokenizer.encode("-", add_special_tokens=False)[-1]
        self.eos_tok_id = (
            tokenizer.eos_token_id
            if tokenizer.eos_token_id is not None
            else tokenizer.encode("\n", add_special_tokens=False)[-1]
        )
        self.nl_tok_id = tokenizer.encode("\n", add_special_tokens=False)[-1]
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
        out_ids = self.digit_tok_ids + [self.minus_tok_id, self.nl_tok_id]
        if (len(set(out_ids))!=len(out_ids)or any(not 0<=t<self.vocab_size for t in out_ids)
           or any(tokenizer.decode([t]).strip()!=v for t,v in zip(out_ids,"0123456789-"))):
            raise ValueError("Supply a tokenizer with individually decodable digits, minus and terminator")
        self.register_buffer("out_tok_ids", torch.tensor(out_ids, dtype=torch.long))

    @torch.no_grad()
    def _parse_sequence_tensor(self, input_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Decode one complete input. Do not match a truncated long operand."""
        if input_ids.ndim!=2 or len(input_ids)!=1:raise ValueError("Pass one token sequence")
        text=self.tokenizer.decode(input_ids[0].tolist(),skip_special_tokens=True)
        m=re.search(r"(?<![\w.+*/-])([0-9]{1,6})\s*(\+|-|\*|//|/)\s*([0-9]{1,6})\s*=\s*(-?[0-9]*)\Z",text)
        if not m or text[:m.start()].rstrip().endswith(("+","-","/","*",".")):return None
        a,op,b,prefix=m.groups()
        if int(b)==0 and op in ("/","//"):return None
        state=self.alu.encode_registers(int(a),int(b),op,device=self.tok_sym_table.device)
        return state,op,prefix

    @torch.no_grad()
    def compute_logit_delta(
        self, input_ids: torch.Tensor, vocab_size: int, dtype: torch.dtype
    ) -> torch.Tensor:
        """Return a batch of suggestions. Abstain on fractional division or bad prefixes."""
        if (input_ids.ndim!=2 or not dtype.is_floating_point or
            vocab_size<=int(self.out_tok_ids.max())):
            raise ValueError("Expected token batches and compatible floating logits")
        delta=torch.zeros(len(input_ids),vocab_size,device=input_ids.device,dtype=dtype)
        work=[]
        for i,single in enumerate(input_ids):
            item=self._parse_sequence_tensor(single.unsqueeze(0))
            if item is not None:work.append((i,*item))
        if not work:return delta
        states=self.alu(torch.stack([s for i,s,op,p in work]))
        for (i,_,op,prefix),state in zip(work,states):
            if not bool(torch.isfinite(state).all()):continue
            val,rem=self.alu.decode_registers(state)
            result=str(val)
            if op=="/" and rem or not result.startswith(prefix):continue
            step=len(prefix)
            tok=self.nl_tok_id if step==len(result)else (
                self.minus_tok_id if result[step]=="-"else self.digit_tok_ids[int(result[step])])
            delta[i,tok]=100.
        return delta


class GraftedCalculatorHost(nn.Module):
    """Runtime-only wrapper for compatible decoder outputs. It does not alter stored weights."""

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
