"""High-Level Python-to-Weights Neural Compiler DSL (wsp_compiler.py).

Compiles clean, high-level Pythonic math, logic, spline, and looped recurrent algorithms
directly into exact, zero-gradient-descent PyTorch `ReGLULayer` + `ExactStepBank` weights!

Instead of manually calculating matrix row/column indices:
    g = CircuitGraph()
    x, y, flag = g.inputs("x", "y", "flag")
    out = g.mux(g.step_ge(flag, 0.5), x * y + 1.0, g.max(x, y))
    net = g.compile([out])  # -> pure PyTorch nn.Module (ReGLULayer stages + ExactStepBank)!

Supported DSL operations:
  - Affine folding    : +, -, unary -, scalar * (folded into zero-cost linear dicts!)
  - Bilinear multiply : a * b (exact 2-neuron ReGLU for all unbounded reals!)
  - Non-linearities   : relu(a), abs(a), min(a, b), max(a, b)
  - Crisp indicators  : step_ge(a, thr, eps) via zero-cancellation nested-clamp `1 - ReLU(1 - ReLU(z))`
  - Branchless select : mux(cond, a, b) = b + cond * (a - b) (exact 1-neuron ReGLU!)
  - 1D Spline / LUT   : pwl_table(x, xs, ys) -> exact piecewise-linear ReLU table for any 1D function!
  - Looped Recurrence : compile_looped(state_names, step_fn, num_loops) -> ONE shared looped block!

Usage:
    python wsp_tools/wsp_compiler.py --verify
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from wsp_tools.wsp_math_engine import ExactStepBank, ReGLULayer, _ReGLUBuilder

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)


class Expr:
    """Symbolic node in a `CircuitGraph` supporting natural Python operators (+, -, *, etc.)."""

    def __init__(self, graph: "CircuitGraph", node_id: int, depth: int):
        self.g = graph
        self.id = node_id
        self.depth = depth

    def _wrap(self, other: Union["Expr", float, int]) -> "Expr":
        if isinstance(other, Expr):
            return other
        return self.g.const(float(other))

    def __add__(self, other: Union["Expr", float, int]) -> "Expr":
        return self.g._add_affine(self, self._wrap(other), 1.0)

    def __radd__(self, other: Union[float, int]) -> "Expr":
        return self.g._add_affine(self._wrap(other), self, 1.0)

    def __sub__(self, other: Union["Expr", float, int]) -> "Expr":
        return self.g._add_affine(self, self._wrap(other), -1.0)

    def __rsub__(self, other: Union[float, int]) -> "Expr":
        return self.g._add_affine(self._wrap(other), self, -1.0)

    def __neg__(self) -> "Expr":
        return self.g._scale_affine(self, -1.0)

    def __mul__(self, other: Union["Expr", float, int]) -> "Expr":
        if isinstance(other, (int, float)):
            return self.g._scale_affine(self, float(other))
        return self.g.mul(self, other)

    def __rmul__(self, other: Union[float, int]) -> "Expr":
        return self.g._scale_affine(self, float(other))


class CompiledCircuit(nn.Module):
    """Pure PyTorch neural module emitted by `CircuitGraph.compile()` (zero Python math in forward!)."""

    def __init__(
        self,
        in_dim: int,
        total_dim: int,
        stages: List[Tuple[Optional[ReGLULayer], Optional[ExactStepBank]]],
        out_indices: List[int],
        num_loops: int = 1,
        loop_state_dim: int = 0,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.total_dim = total_dim
        self.out_indices = out_indices
        self.num_loops = num_loops
        self.loop_state_dim = loop_state_dim

        self.reglu_stages = nn.ModuleList([r if r is not None else nn.Identity() for r, _ in stages])
        self.step_stages = nn.ModuleList([s if s is not None else nn.Identity() for _, s in stages])
        self._has_reglu = [r is not None for r, _ in stages]
        self._has_step = [s is not None for _, s in stages]

        # Exact linear readout matrix mapping workspace [total_dim] -> [len(out_indices)]
        self.readout = nn.Linear(total_dim, len(out_indices), bias=False).double()
        with torch.no_grad():
            self.readout.weight.zero_()
            for r, idx in enumerate(out_indices):
                self.readout.weight[r, idx] = 1.0
        for p in self.parameters():
            p.requires_grad_(False)

    def _run_once(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        h = torch.zeros(B, self.total_dim, dtype=torch.float64, device=x.device)
        h[:, : self.in_dim] = x.to(dtype=torch.float64)
        for i in range(len(self.reglu_stages)):
            delta = torch.zeros_like(h)
            if self._has_reglu[i]:
                delta = delta + self.reglu_stages[i](h)
            if self._has_step[i]:
                delta = delta + self.step_stages[i](h)
            h = h + delta
        return self.readout(h)

    def forward(self, x: torch.Tensor, num_loops: Optional[int] = None) -> torch.Tensor:
        loops = self.num_loops if num_loops is None else num_loops
        cur = x.to(dtype=torch.float64)
        if loops <= 1:
            return self._run_once(cur)
        # Looped mode: feedback first `loop_state_dim` outputs into state inputs on each loop pass!
        for _ in range(loops):
            nxt = self._run_once(cur)
            if self.loop_state_dim > 0 and cur.shape[1] > self.loop_state_dim:
                cur = torch.cat([nxt[:, : self.loop_state_dim], cur[:, self.loop_state_dim :]], dim=-1)
            else:
                cur = nxt
        return cur[:, : self.loop_state_dim] if self.loop_state_dim > 0 else cur

    def stats(self) -> Dict[str, Any]:
        tot = sum(p.numel() for p in self.parameters())
        nnz = sum(int((p != 0).sum().item()) for p in self.parameters())
        return {
            "stages": len(self.reglu_stages),
            "workspace_dim": self.total_dim,
            "total_params": tot,
            "nonzero_params": nnz,
            "sparsity_pct": round(100.0 * (1.0 - nnz / max(1, tot)), 2),
        }


class CircuitGraph:
    """High-level DAG compiler from Python expressions -> exact ReGLU / ExactStepBank PyTorch weights."""

    def __init__(self):
        self._nodes: List[Dict] = []  # each node corresponds to 1 scalar slot in workspace h[0..N-1]
        self._in_count: int = 0

    def input(self, name: str = "") -> Expr:
        nid = len(self._nodes)
        self._nodes.append({"op": "input", "name": name, "depth": 0})
        self._in_count += 1
        return Expr(self, nid, 0)

    def inputs(self, *names: str) -> List[Expr]:
        return [self.input(n) for n in names]

    def const(self, value: float) -> Expr:
        nid = len(self._nodes)
        self._nodes.append({"op": "linear", "weights": {}, "bias": float(value), "depth": 1})
        return Expr(self, nid, 1)

    def _add_affine(self, a: Expr, b: Expr, sign_b: float) -> Expr:
        d = max(a.depth, b.depth) + 1
        w = {a.id: 1.0}
        w[b.id] = w.get(b.id, 0.0) + sign_b
        nid = len(self._nodes)
        self._nodes.append({"op": "linear", "weights": w, "bias": 0.0, "depth": d})
        return Expr(self, nid, d)

    def _scale_affine(self, a: Expr, scale: float) -> Expr:
        d = a.depth + 1
        nid = len(self._nodes)
        self._nodes.append({"op": "linear", "weights": {a.id: float(scale)}, "bias": 0.0, "depth": d})
        return Expr(self, nid, d)

    def mul(self, a: Expr, b: Expr) -> Expr:
        d = max(a.depth, b.depth) + 1
        nid = len(self._nodes)
        self._nodes.append({"op": "mul", "a": a.id, "b": b.id, "depth": d})
        return Expr(self, nid, d)

    def relu(self, a: Expr) -> Expr:
        d = a.depth + 1
        nid = len(self._nodes)
        self._nodes.append({"op": "relu", "a": a.id, "depth": d})
        return Expr(self, nid, d)

    def abs(self, a: Expr) -> Expr:
        d = a.depth + 1
        nid = len(self._nodes)
        self._nodes.append({"op": "abs", "a": a.id, "depth": d})
        return Expr(self, nid, d)

    def max(self, a: Expr, b: Expr) -> Expr:
        # max(a, b) = b + ReLU(a - b)
        return b + self.relu(a - b)

    def min(self, a: Expr, b: Expr) -> Expr:
        # min(a, b) = a - ReLU(a - b)
        return a - self.relu(a - b)

    def step_ge(self, a: Expr, thr: float, eps: float = 1e-5) -> Expr:
        """Zero-cancellation nested-clamp indicator `1[a >= thr]` via ExactStepBank!"""
        d = a.depth + 1
        nid = len(self._nodes)
        self._nodes.append({"op": "step_ge", "a": a.id, "thr": float(thr), "eps": float(eps), "depth": d})
        return Expr(self, nid, d)

    def mux(self, cond: Expr, if_true: Expr, if_false: Expr) -> Expr:
        """Exact branchless select: `if_false + cond * (if_true - if_false)`!"""
        return if_false + self.mul(cond, if_true - if_false)

    def pwl_table(self, x: Expr, xs: Sequence[float], ys: Sequence[float]) -> Expr:
        """Compile ANY 1D piecewise-linear function defined by sorted knots `(xs, ys)`
        into exact ReLU hinge neurons in a SINGLE stage!
        """
        assert len(xs) == len(ys) and len(xs) >= 2
        d = x.depth + 1
        nid = len(self._nodes)
        self._nodes.append({"op": "pwl", "a": x.id, "xs": [float(v) for v in xs], "ys": [float(v) for v in ys], "depth": d})
        return Expr(self, nid, d)

    def compile(self, outputs: Sequence[Expr], num_loops: int = 1, loop_state_dim: int = 0) -> CompiledCircuit:
        total_dim = len(self._nodes)
        max_depth = max((n["depth"] for n in self._nodes), default=0)
        stages: List[Tuple[Optional[ReGLULayer], Optional[ExactStepBank]]] = []

        for d in range(1, max_depth + 1):
            layer_nodes = [(nid, n) for nid, n in enumerate(self._nodes) if n["depth"] == d]
            rb = _ReGLUBuilder(total_dim, total_dim)
            step_rows: List[Tuple[int, float, float, Dict[int, float]]] = []
            has_reglu = False

            for nid, n in layer_nodes:
                op = n["op"]
                if op == "linear":
                    rb.add_linear(n["weights"], n["bias"], {nid: 1.0})
                    has_reglu = True
                elif op == "mul":
                    rb.add_product({n["a"]: 1.0}, {n["b"]: 1.0}, {nid: 1.0})
                    has_reglu = True
                elif op == "relu":
                    rb.add_relu({n["a"]: 1.0}, 0.0, {nid: 1.0})
                    has_reglu = True
                elif op == "abs":
                    rb.add_relu({n["a"]: 1.0}, 0.0, {nid: 1.0})
                    rb.add_relu({n["a"]: -1.0}, 0.0, {nid: 1.0})
                    has_reglu = True
                elif op == "pwl":
                    xs, ys = n["xs"], n["ys"]
                    # Base line extending left from (xs[0], ys[0]) with initial slope s0
                    s_prev = (ys[1] - ys[0]) / (xs[1] - xs[0])
                    rb.add_linear({n["a"]: s_prev}, ys[0] - s_prev * xs[0], {nid: 1.0})
                    for k in range(1, len(xs) - 1):
                        s_cur = (ys[k + 1] - ys[k]) / (xs[k + 1] - xs[k])
                        ds = s_cur - s_prev
                        if abs(ds) > 1e-12:
                            rb.add_relu({n["a"]: 1.0}, -xs[k], {nid: ds})
                        s_prev = s_cur
                    has_reglu = True
                elif op == "step_ge":
                    inv_e = 1.0 / n["eps"]
                    step_rows.append((n["a"], inv_e, -(n["thr"] - n["eps"]) * inv_e, {nid: 1.0}))

            reglu_mod = rb.build() if has_reglu else None
            step_mod = ExactStepBank(total_dim, total_dim, step_rows, {}) if step_rows else None
            stages.append((reglu_mod, step_mod))

        return CompiledCircuit(
            in_dim=self._in_count,
            total_dim=total_dim,
            stages=stages,
            out_indices=[o.id for o in outputs],
            num_loops=num_loops,
            loop_state_dim=loop_state_dim,
        )


def compile_looped(
    state_names: Sequence[str],
    const_names: Sequence[str],
    step_fn: Callable[[List[Expr], List[Expr]], List[Expr]],
    num_loops: int,
) -> CompiledCircuit:
    """Compile a recurrent algorithm (`next_state = step_fn(state, consts)`) into ONE shared looped circuit!"""
    g = CircuitGraph()
    st_vars = g.inputs(*state_names)
    c_vars = g.inputs(*const_names)
    nxt_vars = step_fn(st_vars, c_vars)
    return g.compile(nxt_vars, num_loops=num_loops, loop_state_dim=len(state_names))


def verify() -> bool:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n=== High-Level Python-to-Weights DSL Compiler Verification ({device}) ===")

    # 1. Complex branched math + spline circuit written in 6 lines of DSL!
    g = CircuitGraph()
    x, y, flag = g.inputs("x", "y", "flag")
    # Compile a 17-knot exact spline approximation of sigmoid(x) on [-6, 6]
    xs = [-6.0 + 0.75 * k for k in range(17)]
    ys = [1.0 / (1.0 + math.exp(-v)) for v in xs]
    sig_x = g.pwl_table(x, xs, ys)
    # Branchless conditional: if flag >= 0.5 -> (x*y + abs(x - y)) else -> min(x, y) + sig_x
    cond = g.step_ge(flag, 0.5, eps=1e-4)
    out = g.mux(cond, x * y + g.abs(x - y), g.min(x, y) + sig_x)
    net = g.compile([out, sig_x]).to(device)

    pts = torch.tensor([
        [3.0, -4.0, 1.0],
        [5.0,  2.0, 1.0],
        [3.0, -4.0, 0.0],
        [0.0,  2.0, 0.0],
        [-3.0, 1.0, 0.0],
    ], dtype=torch.float64, device=device)
    got = net(pts).cpu().tolist()
    exp0 = [
        3.0 * (-4.0) + abs(3.0 - (-4.0)),
        5.0 * 2.0 + abs(5.0 - 2.0),
        min(3.0, -4.0) + (1.0 / (1.0 + math.exp(-3.0))),
        min(0.0, 2.0) + 0.5,
        min(-3.0, 1.0) + (1.0 / (1.0 + math.exp(3.0))),
    ]
    err1 = max(abs(got[i][0] - exp0[i]) for i in range(len(exp0)))
    ok1 = err1 < 1e-6
    print(f"  [1] Branched + Spline DSL Circuit : stats={net.stats()} | max_err={err1:.2e} {'OK' if ok1 else 'FAIL'}")

    # 2. Looped Newton-Raphson Inverse Square Root compiled in 3 LINES of DSL!!
    #    u_{t+1} = u_t * (1.5 - 0.5 * x * u_t^2)  (6 loops!)
    inv_sqrt_net = compile_looped(
        state_names=["u"],
        const_names=["x"],
        step_fn=lambda st, cs: [st[0] * (1.5 - 0.5 * cs[0] * (st[0] * st[0]))],
        num_loops=6,
    ).to(device)
    # Input: [u0=0.5, x=2.0], [u0=0.3, x=9.0], [u0=0.25, x=16.0]
    inp2 = torch.tensor([[0.5, 2.0], [0.3, 9.0], [0.25, 16.0]], dtype=torch.float64, device=device)
    got2 = inv_sqrt_net(inp2).squeeze(-1).cpu().tolist()
    exp2 = [1.0 / math.sqrt(2.0), 1.0 / 3.0, 0.25]
    err2 = max(abs(a - b) for a, b in zip(got2, exp2))
    ok2 = err2 < 1e-12
    print(f"  [2] 3-Line Looped Newton inv_sqrt : stats={inv_sqrt_net.stats()} | max_err={err2:.2e} {'OK' if ok2 else 'FAIL'}")
    return ok1 and ok2


def main():
    ap = argparse.ArgumentParser(description="High-Level Python-to-Weights Neural Compiler DSL")
    ap.add_argument("--verify", action="store_true")
    ap.parse_args()
    sys.exit(0 if verify() else 1)


if __name__ == "__main__":
    main()
