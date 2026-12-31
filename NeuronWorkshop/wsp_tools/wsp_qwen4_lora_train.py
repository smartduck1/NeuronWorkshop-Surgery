"""Apply parallel low-rank residual paths to compatible linear modules."""

from __future__ import annotations


import math


from typing import Optional

import torch

import torch.nn as nn

import torch.nn.functional as F


class ParallelResidualOrthLoRA(nn.Module):
    """Exact `strata-q4-lite` `q4_loop.hpp` residual LoRA (`y += scale * B(A x)`, shape D -> r -> D)
    trained strictly orthogonal to active GPU ports `[Q_port | Q_calc | Q_code]` AND prior Loop LoRAs!"""

    def __init__(
        self,
        hidden: int,
        rank: int = 16,
        alpha: float = 32.0,
        V_forb: Optional[torch.Tensor] = None,
        device="cpu",
    ):
        super().__init__()
        self.scale = float(alpha) / float(rank)
        self.lora_A = nn.Parameter(torch.empty(rank, hidden, device=device, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(hidden, rank, device=device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))
        self.register_buffer(
            "V_forb", V_forb.to(device, dtype=torch.float32) if V_forb is not None else None
        )
        self.project_weights()

    @torch.no_grad()
    def project_weights(self):
        if self.V_forb is not None:
            self.lora_A.data.sub_(self.lora_A.data @ self.V_forb.T @ self.V_forb)

    @torch.no_grad()
    def project_grads(self):
        if self.lora_A.grad is not None and self.V_forb is not None:
            self.lora_A.grad.sub_(self.lora_A.grad @ self.V_forb.T @ self.V_forb)

    @torch.no_grad()
    def max_leakage(self) -> float:
        if self.V_forb is None:
            return 0.0
        an = F.normalize(self.lora_A.data, dim=-1)
        return float((an @ self.V_forb.T).abs().max().item())

    def delta(self, x: torch.Tensor) -> torch.Tensor:
        dev = self.lora_A.device
        xf = x.to(dev, dtype=torch.float32) if x.device != dev else x.float()
        out = F.linear(F.linear(xf, self.lora_A), self.lora_B) * self.scale
        return out.to(device=x.device, dtype=x.dtype)
