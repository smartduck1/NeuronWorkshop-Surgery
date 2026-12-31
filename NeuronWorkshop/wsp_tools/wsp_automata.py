"""Represent small bracket, bitwise, graph and calendar computations using fixed neural operations."""

from __future__ import annotations

import datetime


from typing import Dict, List, Sequence, Tuple


import torch

import torch.nn as nn

import torch.nn.functional as F

from .wsp_math_engine import _ReGLUBuilder, ReGLULayer


class LoopedCharBracketAutomaton(nn.Module):
    """Pure looped ReGLU pushdown automaton + exact character/word/line counter.

    Processes a sequence of per-character one-hot signals `[B, T, IN_SYM]` via a single
    shared recurrent ReGLU block:
        for t in range(T):
            h = h + step_block(cat([h, sym[:, t]]))

    IN_SYM (10 dims):
      0: is_target_char (matches target ASCII char)
      1: is_space_or_delim (whitespace boundary for word count)
      2: is_newline
      3: is_open_paren '('   (stack code 1)
      4: is_open_brack '['   (stack code 2)
      5: is_open_brace '{'   (stack code 3)
      6: is_close_paren ')'  (expects code 1)
      7: is_close_brack ']'  (expects code 2)
      8: is_close_brace '}'  (expects code 3)
      9: is_nonspace_char
    """

    MAX_DEPTH = 16
    IN_SYM = 10
    OFF_CHAR_CNT = 0
    OFF_WORD_CNT = 1
    OFF_LINE_CNT = 2
    OFF_IN_WORD = 3
    OFF_STACK = 4
    OFF_SP = 20
    OFF_ERR = 37
    OFF_LEN = 38
    OFF_GATE = 39
    H = 40
    S1_IN = H + IN_SYM
    BUS_TOP_CODE = S1_IN + 0
    BUS_MISMATCH = S1_IN + 1
    BUS_PUSH_VAL = S1_IN + 2
    BUS_IS_OPEN = S1_IN + 3
    BUS_IS_CLOSE = S1_IN + 4
    MID_DIM = S1_IN + 5

    def __init__(self):
        super().__init__()
        self.stage1 = self._compile_stage1()
        self.stage2 = self._compile_stage2()
        self.register_buffer("P1", torch.zeros(self.MID_DIM, self.S1_IN, dtype=torch.float64))
        self.P1[: self.S1_IN, : self.S1_IN] = torch.eye(self.S1_IN, dtype=torch.float64)
        for p in self.parameters():
            p.requires_grad_(False)

    def _compile_stage1(self) -> ReGLULayer:
        b = _ReGLUBuilder(self.S1_IN, self.MID_DIM)
        s = self.H
        for sp in range(1, self.MAX_DEPTH + 1):
            b.add_gated(
                {self.OFF_SP + sp: 1.0},
                0.0,
                {self.OFF_STACK + sp - 1: 1.0},
                0.0,
                {self.BUS_TOP_CODE: 1.0},
            )
        b.add_linear({s + 3: 1.0, s + 4: 2.0, s + 5: 3.0}, 0.0, {self.BUS_PUSH_VAL: 1.0})
        b.add_linear({s + 3: 1.0, s + 4: 1.0, s + 5: 1.0}, 0.0, {self.BUS_IS_OPEN: 1.0})
        b.add_linear({s + 6: 1.0, s + 7: 1.0, s + 8: 1.0}, 0.0, {self.BUS_IS_CLOSE: 1.0})
        return b.build()

    def _compile_stage2(self) -> ReGLULayer:
        b = _ReGLUBuilder(self.MID_DIM, self.H)
        s = self.H
        g = self.OFF_GATE
        b.add_gated({g: 1.0}, 0.0, {s + 0: 1.0}, 0.0, {self.OFF_CHAR_CNT: 1.0})
        b.add_gated({g: 1.0}, 0.0, {s + 2: 1.0}, 0.0, {self.OFF_LINE_CNT: 1.0})
        b.add_gated({g: 1.0}, 0.0, {}, 1.0, {self.OFF_LEN: 1.0})
        b.add_gated(
            {g: 1.0, s + 9: 1.0, self.OFF_IN_WORD: -1.0}, -1.0, {}, 1.0, {self.OFF_WORD_CNT: 1.0}
        )
        b.add_gated(
            {g: 1.0}, 0.0, {s + 9: 1.0, self.OFF_IN_WORD: -1.0}, 0.0, {self.OFF_IN_WORD: 1.0}
        )
        for sp in range(self.MAX_DEPTH):
            gw = {g: 1.0, self.OFF_SP + sp: 1.0, self.BUS_IS_OPEN: 1.0}
            b.add_gated(
                gw,
                -2.0,
                {self.BUS_PUSH_VAL: 1.0, self.OFF_STACK + sp: -1.0},
                0.0,
                {self.OFF_STACK + sp: 1.0},
            )
            b.add_gated(gw, -2.0, {}, 1.0, {self.OFF_SP + sp: -1.0, self.OFF_SP + sp + 1: 1.0})
        b.add_gated(
            {g: 1.0, self.OFF_SP + 0: 1.0, self.BUS_IS_CLOSE: 1.0},
            -2.0,
            {},
            1.0,
            {self.OFF_ERR: 1.0},
        )
        for c_idx, expected_code in ((6, 1.0), (7, 2.0), (8, 3.0)):
            b.add_relu(
                {self.BUS_TOP_CODE: 1.0, g: 5.0, s + c_idx: 5.0, self.OFF_SP + 0: -5.0},
                -expected_code - 10.0,
                {self.OFF_ERR: 1.0},
            )
            b.add_relu(
                {self.BUS_TOP_CODE: -1.0, g: 5.0, s + c_idx: 5.0, self.OFF_SP + 0: -5.0},
                expected_code - 10.0,
                {self.OFF_ERR: 1.0},
            )
        for sp in range(1, self.MAX_DEPTH + 1):
            gw = {g: 1.0, self.OFF_SP + sp: 1.0, self.BUS_IS_CLOSE: 1.0}
            b.add_gated(
                gw, -2.0, {self.OFF_STACK + sp - 1: -1.0}, 0.0, {self.OFF_STACK + sp - 1: 1.0}
            )
            b.add_gated(gw, -2.0, {}, 1.0, {self.OFF_SP + sp: -1.0, self.OFF_SP + sp - 1: 1.0})
        return b.build()

    def forward(self, sym_seq: torch.Tensor, active_gate: float = 1.0) -> torch.Tensor:
        """sym_seq: [B, T, 10] -> returns final state h [B, H]."""
        B, T, _ = sym_seq.shape
        dev = self.P1.device
        seq = sym_seq.to(device=dev, dtype=torch.float64)
        h = torch.zeros(B, self.H, dtype=torch.float64, device=dev)
        h[:, self.OFF_GATE] = active_gate
        h[:, self.OFF_SP + 0] = 1.0
        for t in range(T):
            inp = torch.cat([h, seq[:, t, :]], dim=-1)
            mid = F.linear(inp, self.P1) + self.stage1(inp)
            h = h + self.stage2(mid)
        return h

    @torch.no_grad()
    def analyze_text(self, text: str, target_char: str = "r") -> Dict:
        T = len(text)
        sym = torch.zeros(1, max(1, T), self.IN_SYM, dtype=torch.float64)
        tc = target_char.lower()
        for t, ch in enumerate(text):
            if ch.lower() == tc:
                sym[0, t, 0] = 1.0
            if ch.isspace():
                sym[0, t, 1] = 1.0
            else:
                sym[0, t, 9] = 1.0
            if ch == "\n":
                sym[0, t, 2] = 1.0
            if ch == "(":
                sym[0, t, 3] = 1.0
            elif ch == "[":
                sym[0, t, 4] = 1.0
            elif ch == "{":
                sym[0, t, 5] = 1.0
            elif ch == ")":
                sym[0, t, 6] = 1.0
            elif ch == "]":
                sym[0, t, 7] = 1.0
            elif ch == "}":
                sym[0, t, 8] = 1.0
        h = self.forward(sym, active_gate=1.0 if T > 0 else 0.0)[0]
        sp = int(h[self.OFF_SP : self.OFF_SP + self.MAX_DEPTH + 1].argmax().item())
        err = float(h[self.OFF_ERR].item())
        return {
            "target_char": target_char,
            "char_count": int(round(float(h[self.OFF_CHAR_CNT].item()))),
            "word_count": int(round(float(h[self.OFF_WORD_CNT].item()))),
            "line_count": int(round(float(h[self.OFF_LINE_CNT].item()))) + (1 if T > 0 else 0),
            "char_len": int(round(float(h[self.OFF_LEN].item()))),
            "unclosed_depth": sp,
            "brackets_balanced": err < 0.5 and sp == 0,
        }


class LoopedBitwiseALU(nn.Module):
    """Exact 32-bit bitwise logic (AND, OR, XOR, NOT, SHL, SHR, ADD) compiled purely into ReLU weights!
    Also computes exact IPv4 CIDR subnet network, broadcast, mask, and host count.
    """

    BITS = 32
    NUM_OPS = 7
    OFF_A = 0
    OFF_B = 32
    OFF_OP = 64
    OFF_GATE = 71
    H = 72

    def __init__(self):
        super().__init__()
        self.step_layer = self._compile_step()
        for p in self.parameters():
            p.requires_grad_(False)

    def _compile_step(self) -> ReGLULayer:
        """Single shared ReGLU step updating A (and B during ADD) purely via exact ReLU bit gates."""
        b = _ReGLUBuilder(self.H, self.H)
        g = self.OFF_GATE
        op_and, op_or, op_xor, op_not, op_shl, op_shr, op_add = [self.OFF_OP + i for i in range(7)]
        for i in range(self.BITS):
            ai = self.OFF_A + i
            bi = self.OFF_B + i
            b.add_relu({ai: 1.0, bi: -1.0, g: 2.0, op_and: 2.0}, -4.0, {ai: -1.0})
            b.add_relu({bi: 1.0, ai: -1.0, g: 2.0, op_or: 2.0}, -4.0, {ai: 1.0})
            b.add_relu({bi: 1.0, ai: -1.0, g: 2.0, op_xor: 2.0}, -4.0, {ai: 1.0})
            b.add_relu({ai: 1.0, bi: 1.0, g: 2.0, op_xor: 2.0}, -5.0, {ai: -1.0})
            b.add_gated({g: 1.0, op_not: 1.0}, -1.0, {ai: -2.0}, 1.0, {ai: 1.0})
            if i == 0:
                b.add_gated({g: 1.0, op_shl: 1.0}, -1.0, {ai: -1.0}, 0.0, {ai: 1.0})
            else:
                b.add_gated(
                    {g: 1.0, op_shl: 1.0}, -1.0, {self.OFF_A + i - 1: 1.0, ai: -1.0}, 0.0, {ai: 1.0}
                )
            if i == self.BITS - 1:
                b.add_gated({g: 1.0, op_shr: 1.0}, -1.0, {ai: -1.0}, 0.0, {ai: 1.0})
            else:
                b.add_gated(
                    {g: 1.0, op_shr: 1.0}, -1.0, {self.OFF_A + i + 1: 1.0, ai: -1.0}, 0.0, {ai: 1.0}
                )
            b.add_relu({bi: 1.0, ai: -1.0, g: 2.0, op_add: 2.0}, -4.0, {ai: 1.0})
            b.add_relu({ai: 1.0, bi: 1.0, g: 2.0, op_add: 2.0}, -5.0, {ai: -1.0})
            b.add_gated({g: 1.0, op_add: 1.0}, -1.0, {bi: -1.0}, 0.0, {bi: 1.0})
            if i > 0:
                b.add_relu(
                    {self.OFF_A + i - 1: 1.0, self.OFF_B + i - 1: 1.0, g: 2.0, op_add: 2.0},
                    -5.0,
                    {bi: 1.0},
                )
        return b.build()

    @staticmethod
    def int_to_bits(val: int, device=None) -> torch.Tensor:
        return torch.tensor([val >> i & 1 for i in range(32)], dtype=torch.float64, device=device)

    @staticmethod
    def bits_to_int(bits: torch.Tensor) -> int:
        arr = [int(round(float(bits[i].item()))) for i in range(32)]
        res = 0
        for i in range(31, -1, -1):
            res = res << 1 | arr[i] & 1
        return res

    @torch.no_grad()
    def run_op(self, a: int, b_val: int, op: str, loops: int = 1) -> int:
        dev = self.step_layer.w_gate.weight.device
        op_map = {"and": 0, "or": 1, "xor": 2, "not": 3, "shl": 4, "shr": 5, "add": 6}
        h = torch.zeros(1, self.H, dtype=torch.float64, device=dev)
        h[0, 0:32] = self.int_to_bits(a, dev)
        h[0, 32:64] = self.int_to_bits(b_val, dev)
        h[0, self.OFF_OP + op_map[op]] = 1.0
        h[0, self.OFF_GATE] = 1.0
        n_loops = 32 if op == "add" else loops
        for _ in range(n_loops):
            h = h + self.step_layer(h)
        return self.bits_to_int(h[0, 0:32])

    @torch.no_grad()
    def cidr_info(self, cidr: str) -> Dict:
        ip_str, pref_str = cidr.strip().split("/")
        prefix = int(pref_str)
        octs = [int(x) for x in ip_str.split(".")]
        ip_int = octs[0] << 24 | octs[1] << 16 | octs[2] << 8 | octs[3]
        mask = self.run_op(4294967295, 0, "shl", loops=32 - prefix) if prefix > 0 else 0
        inv_mask = self.run_op(mask, 0, "not", loops=1)
        network = self.run_op(ip_int, mask, "and", loops=1)
        broadcast = self.run_op(network, inv_mask, "or", loops=1)
        fmt = lambda v: ".".join((str(v >> s & 255) for s in (24, 16, 8, 0)))
        usable = max(0, (1 << 32 - prefix) - 2) if prefix <= 30 else 1 if prefix == 32 else 2
        return {
            "cidr": cidr,
            "mask": fmt(mask),
            "network": fmt(network),
            "broadcast": fmt(broadcast),
            "usable_hosts": usable,
        }


class LoopedGraphBellmanFordALU(nn.Module):
    """Exact Shortest Path on weighted directed graphs (up to V=12 nodes) via
    compiled Min-Plus ReLU Matrix Relaxation:
        min(a, b) = a - ReLU(a - b)
    Run V - 1 = 11 iterations of ONE shared looped weight block!
    """

    V = 12
    INF = 1000000.0

    def __init__(self):
        super().__init__()
        self.register_buffer("eye", torch.eye(self.V, dtype=torch.float64))

    @staticmethod
    def relu_min(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Exact min(a, b) = a - ReLU(a - b) purely via ReLU!"""
        return a - F.relu(a - b)

    def loop_step(
        self, dist: torch.Tensor, adj: torch.Tensor, active_gate: float = 1.0
    ) -> torch.Tensor:
        """One Bellman-Ford relaxation pass using ONLY addition & ReLU min-reduction!"""
        cand = dist.unsqueeze(-1) + adj
        best = dist
        for u in range(self.V):
            best = self.relu_min(best, cand[:, u, :])
        return dist + active_gate * (best - dist)

    @torch.no_grad()
    def shortest_paths(
        self, n_nodes: int, edges: Sequence[Tuple[int, int, float]], src: int
    ) -> List[float]:
        dev = self.eye.device
        adj = torch.full((1, self.V, self.V), self.INF, dtype=torch.float64, device=dev)
        for i in range(self.V):
            adj[0, i, i] = 0.0
        for u, v, w in edges:
            adj[0, u, v] = min(float(adj[0, u, v].item()), float(w))
        dist = torch.full((1, self.V), self.INF, dtype=torch.float64, device=dev)
        dist[0, src] = 0.0
        for _ in range(self.V - 1):
            dist = self.loop_step(dist, adj, active_gate=1.0)
        return [float(dist[0, i].item()) for i in range(n_nodes)]


class LoopedCalendarALU(nn.Module):
    """Exact Gregorian Calendar / Day-of-Week / Date-Offset engine via compiled ReLU modular staircase!
    Computes exact `floor(x / m)` and `x mod 7` purely in ReGLU weights!
    """

    DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")

    def __init__(self):
        super().__init__()
        self.mod7_s1 = self._build_div_stage(step=700, k_min=-60, k_max=60)
        self.mod7_s2 = self._build_div_stage(step=70, k_min=0, k_max=10)
        self.mod7_s3 = self._build_div_stage(step=7, k_min=0, k_max=10)
        for p in self.parameters():
            p.requires_grad_(False)

    @staticmethod
    def _build_div_stage(step: int, k_min: int, k_max: int) -> ReGLULayer:
        """Maps scalar x -> x - step * floor(x / step) cleanly via exact ReLU staircase."""
        b = _ReGLUBuilder(1, 1)
        b.add_linear({0: 1.0}, -float(k_min * step), {0: 1.0})
        for k in range(k_min + 1, k_max + 1):
            thr = float(k * step)
            b.add_relu({0: 2.0}, -2.0 * (thr - 0.5), {0: -float(step)})
            b.add_relu({0: 2.0}, -2.0 * thr, {0: float(step)})
        return b.build()

    @torch.no_grad()
    def day_of_week_from_unix_days(self, unix_days: int) -> str:
        """1970-01-01 was Thursday (index 3 in Mon=0..Sun=6)."""
        dev = self.mod7_s1.w_gate.weight.device
        x = torch.tensor([[float(unix_days + 3)]], dtype=torch.float64, device=dev)
        x = self.mod7_s1(x)
        x = self.mod7_s2(x)
        x = self.mod7_s3(x)
        idx = int(round(float(x[0, 0].item()))) % 7
        return self.DAYS[idx]

    @torch.no_grad()
    def date_info(self, year: int, month: int, day: int, add_days: int = 0) -> Dict:
        base = datetime.date(year, month, day)
        target = base + datetime.timedelta(days=add_days)
        unix_days = (target - datetime.date(1970, 1, 1)).days
        dow = self.day_of_week_from_unix_days(unix_days)
        return {"date": target.isoformat(), "day_of_week": dow, "unix_days": unix_days}


class SparseNeuralROM(nn.Module):
    """Exact zero-interference Sparse Associative Key-Value Memory (from
    'Weight-Space Programming Doesn't Need Transformers') + Unit Converter!

    Architecture:
      - Exact sparse key-matching layer: `score = ReLU(W_keys @ q - (1 - eps)) / eps`
      - Exact value readout: `val = W_vals @ score`
      - Zero interference between stored facts; exact 0.0 when no key matches (dormant!).
    """

    CONSTANTS: Dict[str, Tuple[float, str]] = {
        "c": (299792458.0, "m/s"),
        "g": (9.80665, "m/s^2"),
        "G": (6.6743e-11, "m^3/(kg*s^2)"),
        "h": (6.62607015e-34, "J*s"),
        "k_B": (1.380649e-23, "J/K"),
        "N_A": (6.02214076e23, "1/mol"),
        "R": (8.314462618, "J/(mol*K)"),
        "M_earth": (5.9722e24, "kg"),
        "R_earth": (6371000.0, "m"),
        "m_e": (9.1093837e-31, "kg"),
        "q_e": (1.602176634e-19, "C"),
        "mol_H": (1.00794, "g/mol"),
        "mol_C": (12.011, "g/mol"),
        "mol_N": (14.0067, "g/mol"),
        "mol_O": (15.999, "g/mol"),
        "mol_Na": (22.98977, "g/mol"),
        "mol_Cl": (35.453, "g/mol"),
        "mol_Fe": (55.845, "g/mol"),
        "mol_Au": (196.96657, "g/mol"),
    }
    UNIT_CONVERSIONS: Dict[Tuple[str, str], Tuple[float, float]] = {
        ("m/s", "km/h"): (3.6, 0.0),
        ("km/h", "m/s"): (1.0 / 3.6, 0.0),
        ("m/s", "mph"): (2.236936292, 0.0),
        ("km", "mi"): (0.6213711922, 0.0),
        ("mi", "km"): (1.609344, 0.0),
        ("kg", "lb"): (2.2046226218, 0.0),
        ("lb", "kg"): (0.45359237, 0.0),
        ("C", "F"): (1.8, 32.0),
        ("F", "C"): (5.0 / 9.0, -32.0 * 5.0 / 9.0),
        ("C", "K"): (1.0, 273.15),
        ("K", "C"): (1.0, -273.15),
        ("GB", "MiB"): (1000.0**3 / 1024.0**2, 0.0),
        ("GiB", "MB"): (1024.0**3 / 1000.0**2, 0.0),
        ("eV", "J"): (1.602176634e-19, 0.0),
    }

    def __init__(self):
        super().__init__()
        self.key_list = list(self.CONSTANTS.keys())
        self.key_to_idx = {k: i for i, k in enumerate(self.key_list)}
        n_keys = len(self.key_list)
        self.w_key = nn.Linear(n_keys, n_keys, bias=True).double()
        self.w_val = nn.Linear(n_keys, 1, bias=False).double()
        with torch.no_grad():
            self.w_key.weight.copy_(torch.eye(n_keys, dtype=torch.float64) * 10.0)
            self.w_key.bias.fill_(-9.0)
            for i, k in enumerate(self.key_list):
                self.w_val.weight[0, i] = self.CONSTANTS[k][0]
        self.unit_list = list(self.UNIT_CONVERSIONS.keys())
        self.unit_to_idx = {u: i for i, u in enumerate(self.unit_list)}
        n_u = len(self.unit_list)
        b = _ReGLUBuilder(1 + n_u, 1)
        for i, pair in enumerate(self.unit_list):
            sc, off = self.UNIT_CONVERSIONS[pair]
            b.add_gated({1 + i: 1.0}, 0.0, {0: sc}, off, {0: 1.0})
        self.unit_layer = b.build()
        for p in self.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def lookup(self, key: str) -> Tuple[float, str]:
        dev = self.w_key.weight.device
        q = torch.zeros(1, len(self.key_list), dtype=torch.float64, device=dev)
        if key not in self.key_to_idx:
            return (0.0, "")
        q[0, self.key_to_idx[key]] = 1.0
        val = float(self.w_val(F.relu(self.w_key(q)))[0, 0].item())
        return (val, self.CONSTANTS[key][1])

    @torch.no_grad()
    def convert(self, val: float, src_unit: str, dst_unit: str) -> float:
        dev = self.unit_layer.w_gate.weight.device
        inp = torch.zeros(1, 1 + len(self.unit_list), dtype=torch.float64, device=dev)
        inp[0, 0] = float(val)
        pair = (src_unit, dst_unit)
        if pair not in self.unit_to_idx:
            raise ValueError(f"Unknown unit conversion {pair}")
        inp[0, 1 + self.unit_to_idx[pair]] = 1.0
        return float(self.unit_layer(inp)[0, 0].item())
