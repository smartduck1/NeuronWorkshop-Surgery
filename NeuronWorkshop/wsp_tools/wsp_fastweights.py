"""Carry short-term key-value associations across repeated hidden-state updates."""

from __future__ import annotations


from typing import Dict, Optional, Tuple

import torch

import torch.nn as nn

import torch.nn.functional as F


class InLoopFastWeightBlock(nn.Module):
    """Tiny bank of active plastic neurons (`n_neurons x d_val`, default 32 x 32 = 1,024 active weights = 4 KB!)
    that the model updates itself live via the exact Delta Rule inside the loop.
    """

    def __init__(
        self, hidden_size: int = 2304, n_neurons: int = 32, d_val: int = 32, decay: float = 1.0
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.n_neurons = n_neurons
        self.d_val = d_val
        self.decay = decay
        self.register_buffer("W_fast", torch.zeros(d_val, n_neurons, dtype=torch.float64))
        g = torch.Generator().manual_seed(20261203)
        q_k, _ = torch.linalg.qr(torch.randn(hidden_size, n_neurons, generator=g), mode="reduced")
        q_v, _ = torch.linalg.qr(torch.randn(hidden_size, d_val, generator=g), mode="reduced")
        self.register_buffer("P_key", q_k.float())
        self.register_buffer("P_val", q_v.float())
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
        v[1] = 1.0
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
        self, h_key: torch.Tensor, h_target: torch.Tensor, lr: float = 0.85, steps: int = 3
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
        return (err_before, err_after)

    @torch.no_grad()
    def forward_residual_delta(
        self, h_last: torch.Tensor, read_gate: float = 0.0, scale: float = 0.01
    ) -> torch.Tensor:
        """Compute residual stream contribution from `W_fast` onto host `h_last [B, D]`.
        Exact `0.0e+00` when `read_gate == 0.0` OR `W_fast` is all zeros!
        """
        if read_gate == 0.0 or float(self.W_fast.abs().max().item()) == 0.0:
            return torch.zeros_like(h_last)
        dev = h_last.device
        pk = self.P_key.to(dev).double()
        pv = self.P_val.to(dev).double()
        k = F.normalize(torch.matmul(h_last.double(), pk), dim=-1)
        v_read = torch.matmul(k, self.W_fast.T)
        delta = torch.matmul(torch.tanh(v_read * 0.001), pv.T) * (read_gate * scale)
        return delta.to(dtype=h_last.dtype)

    def active_memory_bytes(self) -> int:
        return self.W_fast.numel() * 4
