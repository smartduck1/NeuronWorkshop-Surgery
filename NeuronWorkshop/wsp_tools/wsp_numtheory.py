"""Implement integer and polynomial operations through bounded numerical circuits."""

from __future__ import annotations

import fractions


from typing import List, Sequence, Tuple

import torch

import torch.nn as nn

import torch.nn.functional as F

from .wsp_math_engine import ReGLULayer, _ReGLUBuilder


class LoopedIntDivModALU(nn.Module):
    """Exact integer `(q, r) = divmod(x, m)` purely inside a shared looped ReGLU + ExactStepBank block!

    Algorithm (binary long division from bit k = 29 down to 0 — 30 loop iterations!):
      State h (H = 36 dims):
        OFF_REM = 0        : current remainder (init x)
        OFF_DIV = 1        : divisor m (>= 1)
        OFF_QUO = 2        : accumulated quotient q (init 0)
        OFF_BIT = 3..33    : one-hot bit index [0..30] (0=bit 29, ..., 29=bit 0, 30=HALT)
        OFF_GATE = 34      : 1.0 active, 0.0 dormant
        OFF_GE   = 35      : scratch indicator 1[REM >= 2^k * DIV]

    Each tick k (bit shift s = 29 - t):
      Stage 1: `cand = REM - (2^s) * DIV` -> ExactStepBank computes exact `ge = 1[cand >= 0]`!
               (Because `ExactStepBank` uses `1 - ReLU(1 - ReLU(z))`, `ge` is exact `0.0` or `1.0`
               with ZERO float cancellation even when `2^29 * DIV` is ~`10^15`!)
      Stage 2: Gated by `(GATE, BIT[t], ge)`:
                 REM -= (2^s) * DIV
                 QUO += 2^s
               Advance `BIT[t] -> BIT[t+1]`!
    """

    N_BITS = 30
    OFF_REM = 0
    OFF_DIV = 1
    OFF_QUO = 2
    OFF_BIT = 3
    OFF_GATE = 34
    H = 35
    BUS_GE = H
    MID_DIM = H + N_BITS

    def __init__(self):
        super().__init__()
        self.cmp_bank = self._compile_cmp_bank()
        self.stage2 = self._compile_stage2()
        self.register_buffer("P1", torch.zeros(self.MID_DIM, self.H, dtype=torch.float64))
        self.P1[: self.H, : self.H] = torch.eye(self.H, dtype=torch.float64)
        for p in self.parameters():
            p.requires_grad_(False)

    def _compile_cmp_bank(self) -> nn.Module:
        """Nested-clamp pure-ReLU indicator bank:
            BUS_GE[t] = 1 - ReLU(1 - ReLU(REM - 2^(29-t)*DIV + 1))
        CHECK for integers:
          - If REM >= 2^s * DIV: REM - 2^s*DIV + 1 >= 1 -> ReLU >= 1 -> 1 - ReLU(<=0) = 1.0 EXACT!
          - If REM <= 2^s * DIV - 1: REM - 2^s*DIV + 1 <= 0 -> ReLU = 0 -> 1 - ReLU(1) = 0.0 EXACT!
        ZERO division, ZERO scaling factor, ZERO cancellation!
        """
        w_in = nn.Linear(self.H, self.N_BITS, bias=True).double()
        w_out = nn.Linear(self.N_BITS, self.MID_DIM, bias=False).double()
        with torch.no_grad():
            w_in.weight.zero_()
            w_in.bias.fill_(1.0)
            w_out.weight.zero_()
            for t in range(self.N_BITS):
                s = self.N_BITS - 1 - t
                w_in.weight[t, self.OFF_REM] = 1.0
                w_in.weight[t, self.OFF_DIV] = -float(1 << s)
                w_out.weight[self.BUS_GE + t, t] = 1.0
        for p in w_in.parameters():
            p.requires_grad_(False)
        for p in w_out.parameters():
            p.requires_grad_(False)
        mod = nn.Module()
        mod.w_in = w_in
        mod.w_out = w_out
        return mod

    def _compile_stage2(self) -> ReGLULayer:
        b = _ReGLUBuilder(self.MID_DIM, self.H)
        g = self.OFF_GATE
        for t in range(self.N_BITS):
            s = self.N_BITS - 1 - t
            pow2 = float(1 << s)
            gw = {g: 1.0, self.OFF_BIT + t: 1.0, self.BUS_GE + t: 1.0}
            b.add_gated(gw, -2.0, {self.OFF_DIV: -pow2}, 0.0, {self.OFF_REM: 1.0})
            b.add_gated(gw, -2.0, {}, pow2, {self.OFF_QUO: 1.0})
            b.add_gated(
                {g: 1.0, self.OFF_BIT + t: 1.0},
                -1.0,
                {},
                1.0,
                {self.OFF_BIT + t: -1.0, self.OFF_BIT + t + 1: 1.0},
            )
        return b.build()

    def loop_step(self, h: torch.Tensor) -> torch.Tensor:
        z = self.cmp_bank.w_in(h)
        ind = 1.0 - F.relu(1.0 - F.relu(z))
        mid = F.linear(h, self.P1) + self.cmp_bank.w_out(ind)
        return h + self.stage2(mid)

    def forward(
        self, x: torch.Tensor, m: torch.Tensor, active_gate: float = 1.0
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B = x.shape[0]
        dev = self.P1.device
        h = torch.zeros(B, self.H, dtype=torch.float64, device=dev)
        h[:, self.OFF_REM] = x.to(device=dev, dtype=torch.float64)
        h[:, self.OFF_DIV] = m.to(device=dev, dtype=torch.float64).clamp_min(1.0)
        h[:, self.OFF_BIT + 0] = 1.0
        h[:, self.OFF_GATE] = active_gate
        for _ in range(self.N_BITS):
            h = self.loop_step(h)
        return (h[:, self.OFF_QUO], h[:, self.OFF_REM])


class LoopedNumberTheoryALU(nn.Module):
    """Exact Number Theory, Reduced Fractions, Modular Exponentiation & Combinatorics
    backed by `LoopedIntDivModALU` + compiled ReGLU square-and-multiply weights!
    """

    def __init__(self):
        super().__init__()
        self.divmod_alu = LoopedIntDivModALU()
        bm = _ReGLUBuilder(2, 1)
        bm.add_product({0: 1.0}, {1: 1.0}, {0: 1.0})
        self.mul_layer = bm.build()
        bs1 = _ReGLUBuilder(3, 5)
        bs1.add_linear({0: 1.0}, 0.0, {0: 1.0})
        bs1.add_linear({1: 1.0}, 0.0, {1: 1.0})
        bs1.add_linear({2: 1.0}, 0.0, {2: 1.0})
        bs1.add_product({0: 1.0}, {1: 1.0}, {3: 1.0})
        bs1.add_product({1: 1.0}, {1: 1.0}, {4: 1.0})
        self.pow_s1 = bs1.build()
        bs2 = _ReGLUBuilder(5, 2)
        bs2.add_linear({0: 1.0}, 0.0, {0: 1.0})
        bs2.add_gated({2: 1.0}, 0.0, {3: 1.0, 0: -1.0}, 0.0, {0: 1.0})
        bs2.add_linear({4: 1.0}, 0.0, {1: 1.0})
        self.pow_s2 = bs2.build()
        for p in self.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def _divmod(self, x: int, m: int) -> Tuple[int, int]:
        dev = self.divmod_alu.P1.device
        q, r = self.divmod_alu(
            torch.tensor([float(x)], dtype=torch.float64, device=dev),
            torch.tensor([float(m)], dtype=torch.float64, device=dev),
        )
        return (int(round(float(q[0].item()))), int(round(float(r[0].item()))))

    @torch.no_grad()
    def _mul(self, a: int, b: int) -> int:
        dev = self.divmod_alu.P1.device
        v = self.mul_layer(torch.tensor([[float(a), float(b)]], dtype=torch.float64, device=dev))
        return int(round(float(v[0, 0].item())))

    @torch.no_grad()
    def gcd(self, a: int, b: int) -> int:
        """Looped Euclidean GCD using compiled `LoopedIntDivModALU`!"""
        x, y = (abs(int(a)), abs(int(b)))
        while y > 0:
            _, r = self._divmod(x, y)
            x, y = (y, r)
        return x

    @torch.no_grad()
    def lcm(self, a: int, b: int) -> int:
        if a == 0 or b == 0:
            return 0
        g = self.gcd(a, b)
        q, _ = self._divmod(abs(int(a)), g)
        return self._mul(q, abs(int(b)))

    @torch.no_grad()
    def pow_mod(self, base: int, exp: int, mod: int) -> int:
        """Exact binary modular exponentiation `base^exp mod mod` via looped ReGLU square-and-multiply
        + `LoopedIntDivModALU` (handles huge exponents like 2^100 mod 17, 7^2026 mod 13!).
        """
        if mod == 1:
            return 0
        dev = self.divmod_alu.P1.device
        _, b_cur = self._divmod(abs(base), mod)
        if base < 0 and b_cur > 0:
            b_cur = mod - b_cur
        res = 1
        e = int(exp)
        while e > 0:
            bit = float(e & 1)
            st = torch.tensor([[float(res), float(b_cur), bit]], dtype=torch.float64, device=dev)
            nxt = self.pow_s2(self.pow_s1(st))
            raw_res = int(round(float(nxt[0, 0].item())))
            raw_base = int(round(float(nxt[0, 1].item())))
            _, res = self._divmod(raw_res, mod)
            _, b_cur = self._divmod(raw_base, mod)
            e >>= 1
        return res

    @torch.no_grad()
    def fraction_op(self, p1: int, q1: int, op: str, p2: int, q2: int) -> Tuple[int, int]:
        """Exact reduced fraction arithmetic: (p1/q1) op (p2/q2) -> reduced (p, q) with q > 0!"""
        if op == "+":
            num = self._mul(p1, q2) + self._mul(p2, q1)
            den = self._mul(q1, q2)
        elif op == "-":
            num = self._mul(p1, q2) - self._mul(p2, q1)
            den = self._mul(q1, q2)
        elif op == "*":
            num = self._mul(p1, p2)
            den = self._mul(q1, q2)
        elif op == "/":
            num = self._mul(p1, q2)
            den = self._mul(q1, p2)
        else:
            raise ValueError(f"Unsupported fraction op: {op}")
        if den < 0:
            num, den = (-num, -den)
        if num == 0:
            return (0, 1)
        g = self.gcd(abs(num), den)
        rn, _ = self._divmod(abs(num), g)
        rd, _ = self._divmod(den, g)
        return (-rn if num < 0 else rn, rd)

    @torch.no_grad()
    def factorial(self, n: int) -> int:
        res = 1
        for k in range(2, n + 1):
            res = self._mul(res, k)
        return res

    @torch.no_grad()
    def nPr(self, n: int, r: int) -> int:
        if r < 0 or r > n:
            return 0
        res = 1
        for k in range(n - r + 1, n + 1):
            res = self._mul(res, k)
        return res

    @torch.no_grad()
    def nCr(self, n: int, r: int) -> int:
        if r < 0 or r > n:
            return 0
        r = min(r, n - r)
        res = 1
        for k in range(1, r + 1):
            res = self._mul(res, n - r + k)
            res, _ = self._divmod(res, k)
        return res


class SymbolicPolyCalculusLayer(nn.Module):
    """Exact symbolic polynomial differentiation `d/dx` and integration `int dx`
    represented as SINGLE compiled linear matrices (zero gradient descent)!

    Polynomial P(x) = sum_{k=0}^{MAX_DEG} c_k x^k stored as vector `c in R^{MAX_DEG+1}`:
      - Derivative    : c' = D_mat @ c   where D_mat[k-1, k] = k
      - Antiderivative: C  = I_mat @ c   where I_mat[k+1, k] = 1 / (k + 1)
    """

    MAX_DEG = 10

    def __init__(self):
        super().__init__()
        dim = self.MAX_DEG + 1
        self.D_mat = nn.Linear(dim, dim, bias=False).double()
        self.I_mat = nn.Linear(dim, dim, bias=False).double()
        with torch.no_grad():
            self.D_mat.weight.zero_()
            self.I_mat.weight.zero_()
            for k in range(1, dim):
                self.D_mat.weight[k - 1, k] = float(k)
            for k in range(dim - 1):
                self.I_mat.weight[k + 1, k] = 1.0 / float(k + 1)
        for p in self.parameters():
            p.requires_grad_(False)

    @staticmethod
    def parse_poly(expr: str) -> List[float]:
        """Parse polynomial string like '3x^3 - 2x^2 + 5x - 7' into coefficient vector c[0..MAX_DEG]."""
        s = expr.replace(" ", "").replace("**", "^").replace("*", "")
        s = s.replace("-", "+-")
        coeffs = [0.0] * (SymbolicPolyCalculusLayer.MAX_DEG + 1)
        for term in s.split("+"):
            if not term:
                continue
            if "x" not in term:
                coeffs[0] += float(term)
            else:
                parts = term.split("x")
                c_str = parts[0]
                c_val = 1.0 if c_str in ("", "+") else -1.0 if c_str == "-" else float(c_str)
                deg = int(parts[1][1:]) if len(parts) > 1 and parts[1].startswith("^") else 1
                coeffs[deg] += c_val
        return coeffs

    @staticmethod
    def format_poly(coeffs: Sequence[float], add_const_c: bool = False) -> str:
        terms = []
        for deg in range(len(coeffs) - 1, -1, -1):
            c = coeffs[deg]
            if abs(c) < 1e-09:
                continue
            sign = "-" if c < 0 else "+"
            ac = abs(c)
            frac = fractions.Fraction(ac).limit_denominator(120)
            if abs(float(frac) - ac) < 1e-07:
                c_txt = (
                    str(frac.numerator)
                    if frac.denominator == 1
                    else f"({frac.numerator}/{frac.denominator})"
                )
            else:
                c_txt = f"{ac:.4g}"
            if deg == 0:
                body = c_txt
            elif deg == 1:
                body = "x" if c_txt == "1" else f"{c_txt}x"
            else:
                body = f"x^{deg}" if c_txt == "1" else f"{c_txt}x^{deg}"
            if not terms:
                terms.append(f"-{body}" if sign == "-" else body)
            else:
                terms.append(f" {sign} {body}")
        res = "".join(terms) if terms else "0"
        if add_const_c:
            res = f"{res} + C" if res != "0" else "C"
        return res

    @torch.no_grad()
    def differentiate(self, poly_expr: str) -> str:
        dev = self.D_mat.weight.device
        c = torch.tensor([self.parse_poly(poly_expr)], dtype=torch.float64, device=dev)
        dc = self.D_mat(c)[0].cpu().tolist()
        return self.format_poly(dc)

    @torch.no_grad()
    def integrate(self, poly_expr: str) -> str:
        dev = self.I_mat.weight.device
        c = torch.tensor([self.parse_poly(poly_expr)], dtype=torch.float64, device=dev)
        ic = self.I_mat(c)[0].cpu().tolist()
        return self.format_poly(ic, add_const_c=True)

    @torch.no_grad()
    def definite_integral(self, poly_expr: str, a: float, b: float) -> float:
        """Exact definite integral via single-matrix antiderivative `I_mat` + Vandermonde evaluation."""
        dev = self.I_mat.weight.device
        c = torch.tensor([self.parse_poly(poly_expr)], dtype=torch.float64, device=dev)
        ic = self.I_mat(c)[0]
        pows = torch.arange(ic.shape[0], dtype=torch.float64, device=dev)
        vb = torch.pow(torch.tensor(float(b), dtype=torch.float64, device=dev), pows)
        va = torch.pow(torch.tensor(float(a), dtype=torch.float64, device=dev), pows)
        return float(torch.dot(ic, vb - va).item())
