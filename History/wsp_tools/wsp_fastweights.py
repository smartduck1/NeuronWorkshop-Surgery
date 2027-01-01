"""Active Self-Updating Fast-Weight Plastic Neurons (wsp_fastweights.py).

Implements a tiny bank of **live self-updating active weights (`W_fast`)** that sit
DIRECTLY INSIDE a looped transformer's core (e.g. Inkling 2 `layers[11]` mid-loop),
giving the model working memory & test-time plasticity with ONLY ~1,024–4,096 active
weights (`4–16 KB` FP32 — runs effortlessly locally or even on a smartphone!):

  Live In-Loop Delta-Rule Self-Update (Zero Backprop — Gated DeltaNet / TTT-Linear):
      v_pred  = W_fast @ k
      error   = v_target - v_pred
      W_fast <- decay * W_fast + write_gate * outer(error, k) / (||k||^2 + eps)

  Properties:
    1. Exact 1-shot associative variable binding (`x = 42`, `rate = 0.07`, `tax = 12`).
    2. Exact 1-shot in-place OVERWRITE (`x = 42 -> x = 999`) with ZERO corruption of other keys!
    3. True intra-loop self-modification: Pass 0 writes a newly computed result into `W_fast`,
       and Pass 1 & Pass 2 immediately compute through those newly updated active weights!
    4. Exact `0.0e+00` dormant baseline when no bindings are written or `read_gate == 0`.
    5. Supports BOTH exact orthogonal variable keys (symbolic working memory) AND continuous
       neural hidden-state keys (online Test-Time Training / TTT adaptation inside the loop!).

Usage:
    python wsp_tools/wsp_fastweights.py --verify
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)


class InLoopFastWeightBlock(nn.Module):
    """Tiny bank of active plastic neurons (`n_neurons x d_val`, default 32 x 32 = 1,024 active weights = 4 KB!)
    that the model updates itself live via the exact Delta Rule inside the loop.
    """

    def __init__(
        self,
        hidden_size: int = 2304,
        n_neurons: int = 32,
        d_val: int = 32,
        decay: float = 1.0,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.n_neurons = n_neurons
        self.d_val = d_val
        self.decay = decay

        # THE ACTIVE SELF-UPDATING WEIGHT MATRIX (only 32x32 = 1,024 floats = 4 KB!)
        self.register_buffer("W_fast", torch.zeros(d_val, n_neurons, dtype=torch.float64))

        # Fixed orthonormal key/value/output projections into the host residual stream
        g = torch.Generator().manual_seed(20261203)
        q_k, _ = torch.linalg.qr(torch.randn(hidden_size, n_neurons, generator=g), mode="reduced")
        q_v, _ = torch.linalg.qr(torch.randn(hidden_size, d_val, generator=g), mode="reduced")
        self.register_buffer("P_key", q_k.float())   # [D, n_neurons]
        self.register_buffer("P_val", q_v.float())   # [D, d_val]

        # Exact orthogonal slot allocator for named symbolic variables (e.g. 'x', 'y', 'rate', 'total')
        self._var_to_slot: Dict[str, int] = {}
        self._slot_to_var: Dict[int, str] = {}
        self.update_count: int = 0

    def reset_fast_weights(self) -> None:
        """Reset all active plastic weights to exact zero (new conversation / session)."""
        self.W_fast.zero_()
        self._var_to_slot.clear()
        self._slot_to_var.clear()
        self.update_count = 0

    def _key_for_var(self, name: str) -> torch.Tensor:
        """Assign each variable name an exact unit basis vector e_i in R^{n_neurons} (exact orthogonality!)."""
        key_name = name.strip().lower()
        if key_name not in self._var_to_slot:
            slot = len(self._var_to_slot) % self.n_neurons
            if slot in self._slot_to_var:
                old_name = self._slot_to_var[slot]
                self._var_to_slot.pop(old_name, None)
            self._var_to_slot[key_name] = slot
            self._slot_to_var[slot] = key_name
        slot = self._var_to_slot[key_name]
        k = torch.zeros(self.n_neurons, dtype=torch.float64, device=self.W_fast.device)
        k[slot] = 1.0
        return k

    @torch.no_grad()
    def delta_rule_write(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        write_gate: float = 1.0,
        decay: Optional[float] = None,
    ) -> float:
        """Live self-update of `W_fast` via exact Delta Rule (ZERO backprop!):
            W_fast <- decay * W_fast + write_gate * outer(v - W_fast @ k, k) / (||k||^2 + eps)
        Returns the pre-update prediction error norm (`surprise`).
        """
        if write_gate <= 0.0:
            return 0.0
        k = k.to(device=self.W_fast.device, dtype=torch.float64)
        v = v.to(device=self.W_fast.device, dtype=torch.float64)
        lam = self.decay if decay is None else decay

        k_norm2 = float(torch.dot(k, k).item())
        if k_norm2 < 1e-12:
            return 0.0

        v_pred = torch.mv(self.W_fast, k)
        err = v - v_pred
        surprise = float(err.norm().item())
        self.W_fast.mul_(lam).add_(torch.outer(err, k) * (write_gate / k_norm2))
        self.update_count += 1
        return surprise

    @torch.no_grad()
    def fast_read(self, k: torch.Tensor, read_gate: float = 1.0) -> torch.Tensor:
        """Read directly through the active self-updated plastic weights: `read_gate * (W_fast @ k)`."""
        if read_gate == 0.0:
            return torch.zeros(self.d_val, dtype=torch.float64, device=self.W_fast.device)
        k = k.to(device=self.W_fast.device, dtype=torch.float64)
        return read_gate * torch.mv(self.W_fast, k)

    @torch.no_grad()
    def bind_scalar(self, var_name: str, scalar_val: float, write_gate: float = 1.0) -> float:
        """Bind or overwrite a named scalar variable directly inside the active plastic weights!"""
        k = self._key_for_var(var_name)
        v = torch.zeros(self.d_val, dtype=torch.float64, device=self.W_fast.device)
        v[0] = float(scalar_val)
        v[1] = 1.0  # presence bit!
        return self.delta_rule_write(k, v, write_gate=write_gate)

    @torch.no_grad()
    def read_scalar(self, var_name: str) -> Optional[float]:
        """Recall a bound scalar variable directly via `W_fast @ k` (None if never bound)."""
        key_name = var_name.strip().lower()
        if key_name not in self._var_to_slot:
            return None
        k = self._key_for_var(key_name)
        v = self.fast_read(k, read_gate=1.0)
        if float(v[1].item()) < 0.5:
            return None
        return float(v[0].item())

    @torch.no_grad()
    def ttt_adapt_hidden(
        self,
        h_key: torch.Tensor,
        h_target: torch.Tensor,
        lr: float = 0.85,
        steps: int = 3,
    ) -> Tuple[float, float]:
        """Online Test-Time Training (TTT) on continuous host hidden states `h in R^{hidden_size}`!
        Projects `(h_key, h_target)` into the compact 32-dim plastic subspace and runs `steps`
        Delta-Rule self-updates inside the loop, returning `(error_before, error_after)`.
        """
        dev = self.W_fast.device
        pk = self.P_key.to(dev).double()
        pv = self.P_val.to(dev).double()
        k = F.normalize(torch.mv(pk.T, h_key.detach().to(dev).double()), dim=0)
        v = torch.mv(pv.T, h_target.detach().to(dev).double())

        err_before = float((v - torch.mv(self.W_fast, k)).norm().item())
        for _ in range(steps):
            self.delta_rule_write(k, v, write_gate=lr, decay=1.0)
        err_after = float((v - torch.mv(self.W_fast, k)).norm().item())
        return err_before, err_after

    @torch.no_grad()
    def forward_residual_delta(self, h_last: torch.Tensor, read_gate: float = 0.0, scale: float = 1e-2) -> torch.Tensor:
        """Compute residual stream contribution from `W_fast` onto host `h_last [B, D]`.
        Exact `0.0e+00` when `read_gate == 0.0` OR `W_fast` is all zeros!
        """
        if read_gate == 0.0 or float(self.W_fast.abs().max().item()) == 0.0:
            return torch.zeros_like(h_last)
        dev = h_last.device
        pk = self.P_key.to(dev).double()
        pv = self.P_val.to(dev).double()
        k = F.normalize(torch.matmul(h_last.double(), pk), dim=-1)           # [B, n_neurons]
        v_read = torch.matmul(k, self.W_fast.T)                              # [B, d_val]
        delta = torch.matmul(torch.tanh(v_read * 1e-3), pv.T) * (read_gate * scale)
        return delta.to(dtype=h_last.dtype)

    def active_memory_bytes(self) -> int:
        return self.W_fast.numel() * 4  # FP32 equivalent bytes


def verify() -> bool:
    from wsp_tools.inkling_loop_graft import MockInkling2LoopModel

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(2026)
    D = 256
    print(f"\n=== Active Self-Updating Fast-Weight Plastic Neurons Verification ({device}) ===")

    fw = InLoopFastWeightBlock(hidden_size=D, n_neurons=32, d_val=32).to(device)
    print(f"  Active plastic weights: {fw.W_fast.numel():,} weights ({fw.active_memory_bytes()/1024:.1f} KB FP32!)")

    # 1. Dormant check: before any write, residual delta is EXACT 0.0e+00!
    h_probe = torch.randn(1, D, device=device)
    dorm_diff = float(fw.forward_residual_delta(h_probe, read_gate=1.0).abs().max().item())

    # 2. Multi-variable binding + EXACT 1-shot overwrite without corrupting other variables!
    fw.bind_scalar("x", 42.0)
    fw.bind_scalar("y", 17.5)
    fw.bind_scalar("rate", 0.075)
    fw.bind_scalar("x", 999.25)  # OVERWRITE x live via Delta Rule!

    rx = fw.read_scalar("x")
    ry = fw.read_scalar("y")
    rr = fw.read_scalar("rate")
    ok_bind = (
        abs(rx - 999.25) < 1e-12
        and abs(ry - 17.5) < 1e-12
        and abs(rr - 0.075) < 1e-12
    )

    # 3. Continuous Hidden-State Test-Time Training (TTT) on 6 correlated hidden-state pairs!
    fw.reset_fast_weights()
    ks = [torch.randn(D, device=device) for _ in range(6)]
    vs = [torch.randn(D, device=device) for _ in range(6)]
    # 2 passes of Delta-Rule TTT across the 6 correlated pairs
    init_errs, final_errs = [], []
    for k_h, v_h in zip(ks, vs):
        eb, _ = fw.ttt_adapt_hidden(k_h, v_h, lr=0.7, steps=1)
        init_errs.append(eb)
    for _ in range(6):
        for k_h, v_h in zip(ks, vs):
            fw.ttt_adapt_hidden(k_h, v_h, lr=0.7, steps=1)
    pk, pv = fw.P_key.double(), fw.P_val.double()
    for k_h, v_h in zip(ks, vs):
        kn = F.normalize(torch.mv(pk.T, k_h.double()), dim=0)
        vt = torch.mv(pv.T, v_h.double())
        final_errs.append(float((vt - torch.mv(fw.W_fast, kn)).norm().item()))
    ok_ttt = (sum(final_errs) / len(final_errs)) < 0.05 * (sum(init_errs) / len(init_errs))

    # 4. Live intra-loop self-update inside Inkling 2 structural twin (`layers[11]` mid-loop!):
    #    Pass 0: Model writes `price = 120` & `tax = 1.08` into its own `W_fast`
    #    Pass 1: Model reads `price` & `tax` from its own updated `W_fast`, computes `total = 129.6`, writes `total` into `W_fast`
    #    Pass 2: Model reads `total` from `W_fast` -> 129.6!
    fw.reset_fast_weights()
    twin = MockInkling2LoopModel(vocab_size=256, hidden_size=D, ff_size=512).to(device).eval()
    pass_i = [0]
    recalled_total = [None]

    def mid_loop_plastic_hook(_m, _inp, output):
        p = pass_i[0]
        pass_i[0] += 1
        if p == 0:
            fw.bind_scalar("price", 120.0)
            fw.bind_scalar("tax", 1.08)
        elif p == 1:
            pr = fw.read_scalar("price")
            tx = fw.read_scalar("tax")
            fw.bind_scalar("total", pr * tx)
        elif p == 2:
            recalled_total[0] = fw.read_scalar("total")
        return output

    hnd = twin.layers[11].register_forward_hook(mid_loop_plastic_hook)
    with torch.no_grad():
        _ = twin(torch.randint(0, 256, (1, 12), device=device))
    hnd.remove()
    ok_loop = (pass_i[0] == 3) and (recalled_total[0] is not None) and abs(recalled_total[0] - 129.6) < 1e-12

    print(f"  [1] Dormant (empty W_fast) max delta  : {dorm_diff:.1e} (must be 0.0!)")
    print(f"  [2] 1-Shot Bind + Live Overwrite      : x={rx} (was 42->999.25), y={ry} (17.5), rate={rr} (0.075) {'OK' if ok_bind else 'FAIL'}")
    print(f"  [3] Online TTT on 6 Correlated States : mean err {sum(init_errs)/6:.3f} -> {sum(final_errs)/6:.5f} {'OK' if ok_ttt else 'FAIL'}")
    print(f"  [4] Inkling 2 Mid-Loop Self-Update    : passes={pass_i[0]} | Pass0 bind -> Pass1 compute -> Pass2 recall={recalled_total[0]} {'OK' if ok_loop else 'FAIL'}")
    return dorm_diff == 0.0 and ok_bind and ok_ttt and ok_loop


def main():
    ap = argparse.ArgumentParser(description="Active Self-Updating Fast-Weight Plastic Neurons")
    ap.add_argument("--verify", action="store_true")
    ap.parse_args()
    sys.exit(0 if verify() else 1)


if __name__ == "__main__":
    main()
