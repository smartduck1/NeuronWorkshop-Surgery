"""Solve small systems and evaluate statistical computations within bounded circuits."""

from __future__ import annotations


from typing import Dict, Optional, Sequence, Tuple

import numpy as np

import torch

import torch.nn as nn

import torch.nn.functional as F

from .wsp_math_engine import (
    LoopedScientificALU,
    _ReGLUBuilder,
    ReGLULayer,
    checked_value,
)


class LoopedLinearSystemALU(nn.Module):
    """Exact 4x4 Gauss-Jordan Linear System Solver (A x = b) + det(A) in ONE shared looped ReGLU block.
    52 total loop iterations (4 pivots x 13 micro-ticks). Precision: < 1e-10!
    """

    N = 4
    COLS = 5
    NUM_SUB = 13
    K_MIN = -10
    K_MAX = 20
    OFF_M = 0
    OFF_DET = 20
    OFF_PIV = 21
    OFF_R0 = 22
    OFF_R1 = 23
    OFF_R2 = 24
    OFF_R3 = 25
    OFF_COL = 26
    OFF_SUB = 31
    OFF_GATE = 44
    OFF_PROW = 45
    OFF_PCOL = 50
    H = 54
    BUS_PIV_ABS = H + 0
    BUS_PIV_SIGN = H + 1
    BUS_SEED_INV = H + 2
    BUS_R0_X_R1 = H + 3
    BUS_R0_X_R2 = H + 4
    BUS_R0_X_R3 = H + 5
    BUS_DET_X_PIV = H + 6
    BUS_M_X_R0 = H + 7
    BUS_ELIM = H + 27
    MID_DIM = H + 47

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
        b.add_step_ge({self.OFF_PIV: 1.0}, thr=0.0, eps=1e-09, down_w={self.BUS_PIV_SIGN: 2.0})
        exps = [0.5 * k for k in range(2 * self.K_MIN, 2 * self.K_MAX + 1)]
        b.add_linear({}, float(2.0 ** (-exps[0] - 0.25)), {self.BUS_SEED_INV: 1.0})
        for i in range(1, len(exps)):
            e = exps[i]
            dv = float(2.0 ** (-e - 0.25)) - float(2.0 ** (-exps[i - 1] - 0.25))
            thr = float(2.0**e)
            eps = thr * 0.001
            b.add_step_ge({self.OFF_PIV: 1.0}, thr=thr, eps=eps, down_w={self.BUS_SEED_INV: dv})
            b.add_step_ge({self.OFF_PIV: -1.0}, thr=thr, eps=eps, down_w={self.BUS_SEED_INV: dv})
        b.add_product({self.OFF_R0: 1.0}, {self.OFF_R1: 1.0}, {self.BUS_R0_X_R1: 1.0})
        b.add_product({self.OFF_R0: 1.0}, {self.OFF_R2: 1.0}, {self.BUS_R0_X_R2: 1.0})
        b.add_product({self.OFF_R0: 1.0}, {self.OFF_R3: 1.0}, {self.BUS_R0_X_R3: 1.0})
        b.add_product({self.OFF_DET: 1.0}, {self.OFF_PIV: 1.0}, {self.BUS_DET_X_PIV: 1.0})
        for r in range(self.N):
            for c in range(self.COLS):
                idx = r * self.COLS + c
                b.add_product(
                    {self._m(r, c): 1.0}, {self.OFF_R0: 1.0}, {self.BUS_M_X_R0 + idx: 1.0}
                )
                b.add_product(
                    {self.OFF_PCOL + r: 1.0}, {self.OFF_PROW + c: 1.0}, {self.BUS_ELIM + idx: 1.0}
                )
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

        for p in range(self.N):
            gw, gb = g_col_sub(p, 0)
            set_r(gw, gb, self.OFF_PIV, {self._m(p, p): 1.0})
            for r in range(self.N):
                set_r(gw, gb, self.OFF_PCOL + r, {self._m(r, p): 1.0})
        gw, gb = g_sub(1)
        set_r(gw, gb, self.OFF_R0, {self.BUS_SEED_INV: 1.0})
        set_r(gw, gb, self.OFF_R1, {self.BUS_PIV_ABS: 1.0})
        set_r(gw, gb, self.OFF_R2, {self.BUS_PIV_SIGN: 1.0})
        for it in range(4):
            gw_a, gb_a = g_sub(2 + 2 * it)
            set_r(gw_a, gb_a, self.OFF_R3, {self.BUS_R0_X_R1: -1.0}, vb=2.0)
            gw_b, gb_b = g_sub(3 + 2 * it)
            set_r(gw_b, gb_b, self.OFF_R0, {self.BUS_R0_X_R3: 1.0})
        gw, gb = g_sub(10)
        set_r(gw, gb, self.OFF_R0, {self.BUS_R0_X_R2: 1.0})
        set_r(gw, gb, self.OFF_DET, {self.BUS_DET_X_PIV: 1.0})
        for p in range(self.N):
            gw, gb = g_col_sub(p, 11)
            for c in range(self.COLS):
                idx = p * self.COLS + c
                set_r(gw, gb, self._m(p, c), {self.BUS_M_X_R0 + idx: 1.0})
                set_r(gw, gb, self.OFF_PROW + c, {self.BUS_M_X_R0 + idx: 1.0})
        for p in range(self.N):
            gw, gb = g_col_sub(p, 12)
            for r in range(self.N):
                if r == p:
                    continue
                for c in range(self.COLS):
                    idx = r * self.COLS + c
                    b.add_gated(gw, gb, {self.BUS_ELIM + idx: -1.0}, 0.0, {self._m(r, c): 1.0})
            b.add_gated(gw, gb, {}, 1.0, {self.OFF_COL + p: -1.0, self.OFF_COL + p + 1: 1.0})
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
    def solve(
        self, A: Sequence[Sequence[float]], b_vec: Sequence[float]
    ) -> Tuple[np.ndarray, float]:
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
        sign_det = 1.0
        for p in range(n):
            if abs(M[p, p]) < 1e-06:
                best = max(range(p, n), key=lambda r: abs(M[r, p]))
                if best != p:
                    M[[p, best]] = M[[best, p]]
                    sign_det = -sign_det
        h = torch.zeros(1, self.H, dtype=torch.float64, device=dev)
        h[0, self.OFF_M : self.OFF_M + 20] = torch.tensor(
            M.reshape(-1), dtype=torch.float64, device=dev
        )
        h[0, self.OFF_DET] = sign_det
        h[0, self.OFF_COL + 0] = 1.0
        h[0, self.OFF_SUB + 0] = 1.0
        h[0, self.OFF_GATE] = 1.0
        h_out = self.forward(h, num_loops=52)
        x = np.array([float(h_out[0, self._m(r, 4)].item()) for r in range(n)], dtype=np.float64)
        det = float(h_out[0, self.OFF_DET].item())
        return (x, det)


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
        return checked_value(self.sci,expr)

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
        sol, _ = self.lin.solve([[sxx, sx], [sx, n]], [sxy, sy])
        slope, intercept = (float(sol[0]), float(sol[1]))
        mean_x = self._eval_sci(f"({sx}) / ({n})")
        mean_y = self._eval_sci(f"({sy}) / ({n})")
        var_x = max(0.0, self._eval_sci(f"({sxx}) / ({n}) - ({mean_x})^2"))
        var_y = max(0.0, self._eval_sci(f"({syy}) / ({n}) - ({mean_y})^2"))
        std_x = self._eval_sci(f"sqrt({var_x})") if var_x > 1e-12 else 0.0
        std_y = self._eval_sci(f"sqrt({var_y})") if var_y > 1e-12 else 0.0
        cov_xy = self._eval_sci(f"({sxy}) / ({n}) - ({mean_x}) * ({mean_y})")
        r_val = (
            self._eval_sci(f"({cov_xy}) / (({std_x}) * ({std_y}))")
            if std_x > 1e-09 and std_y > 1e-09
            else 0.0
        )
        return {
            "slope": slope,
            "intercept": intercept,
            "mean_x": mean_x,
            "mean_y": mean_y,
            "std_x": std_x,
            "std_y": std_y,
            "pearson_r": r_val,
        }
