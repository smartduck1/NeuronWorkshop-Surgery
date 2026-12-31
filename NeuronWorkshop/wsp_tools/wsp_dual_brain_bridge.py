"""Learn a low-dimensional correspondence between two sets of activations."""

from __future__ import annotations


import math


from typing import Optional, Tuple

import torch

import torch.nn as nn

import torch.nn.functional as F


class OrthogonalLatentBridge(nn.Module):
    """Exchange residual vectors between unequal widths. Project again after training updates."""

    def __init__(
        self,
        d_a: int = 2304,
        d_b: int = 2048,
        bus_dim: int = 64,
        V_forb_a: Optional[torch.Tensor] = None,
        V_forb_b: Optional[torch.Tensor] = None,
        device: str = "cpu",
    ):
        super().__init__()
        if any(type(v)is not int or v<1 for v in (d_a,d_b,bus_dim)):
            raise ValueError("Expected positive bus and layer widths")
        def basis(x,width):
            if x is None:return None
            if x.ndim!=2 or x.shape[1]!=width or not torch.isfinite(x).all():
                raise ValueError("Supply a finite matrix with one protected direction per row")
            if x.shape[0]==0:return None
            _,s,v=torch.linalg.svd(x.detach().float(),full_matrices=False)
            r=int((s>s.max()*max(x.shape)*torch.finfo(s.dtype).eps).sum())
            if r>=width:raise ValueError("No unprotected directions remain")
            return v[:r].clone() if r else None
        V_forb_a=basis(V_forb_a,d_a)
        V_forb_b=basis(V_forb_b,d_b)
        self.d_a = d_a
        self.d_b = d_b
        self.bus_dim = bus_dim
        self.register_buffer(
            "V_forb_a", V_forb_a.to(device, dtype=torch.float32) if V_forb_a is not None else None
        )
        self.register_buffer(
            "V_forb_b", V_forb_b.to(device, dtype=torch.float32) if V_forb_b is not None else None
        )
        self.a_to_bus = nn.Parameter(torch.randn(d_a, bus_dim, device=device) / math.sqrt(d_a))
        self.bus_to_b = nn.Parameter(
            torch.randn(bus_dim, d_b, device=device) * (0.001 / math.sqrt(bus_dim))
        )
        self.b_to_bus = nn.Parameter(torch.randn(d_b, bus_dim, device=device) / math.sqrt(d_b))
        self.bus_to_a = nn.Parameter(
            torch.randn(bus_dim, d_a, device=device) * (0.001 / math.sqrt(bus_dim))
        )
        self.gate_a2b = nn.Parameter(torch.tensor([0.12], device=device))
        self.gate_b2a = nn.Parameter(torch.tensor([0.12], device=device))
        self.bus_mix_a2b = nn.Parameter(torch.eye(bus_dim, device=device))
        self.bus_mix_b2a = nn.Parameter(torch.eye(bus_dim, device=device))
        self.project_weights()

    @staticmethod
    def _proj_out(mat: torch.Tensor, vf: Optional[torch.Tensor], dim0_is_d: bool) -> None:
        if vf is None:
            return
        if dim0_is_d:
            mat.data.sub_(vf.T @ (vf @ mat.data))
        else:
            mat.data.sub_(mat.data @ vf.T @ vf)

    @torch.no_grad()
    def project_weights(self) -> None:
        self._proj_out(self.a_to_bus, self.V_forb_a, True)
        self._proj_out(self.bus_to_a, self.V_forb_a, False)
        self._proj_out(self.b_to_bus, self.V_forb_b, True)
        self._proj_out(self.bus_to_b, self.V_forb_b, False)

    @torch.no_grad()
    def max_crosstalk(self) -> float:
        mx = 0.0
        for mat, vf, d0 in (
            (self.a_to_bus, self.V_forb_a, True),
            (self.bus_to_a, self.V_forb_a, False),
            (self.b_to_bus, self.V_forb_b, True),
            (self.bus_to_b, self.V_forb_b, False),
        ):
            if vf is None or float(mat.norm().item()) < 1e-08:
                continue
            if d0:
                mn = F.normalize(mat.data, dim=0)
                mx = max(mx, float((vf @ mn).abs().max().item()))
            else:
                mn = F.normalize(mat.data, dim=-1)
                mx = max(mx, float((mn @ vf.T).abs().max().item()))
        return mx

    @staticmethod
    def _last(h,weight):
        if h.ndim not in (2,3) or not h.numel() or h.shape[-1]!=weight.shape[0]:
            raise ValueError("Supply [batch,width] or [batch,time,width] states")
        return (h if h.ndim==2 else h[:,-1,:]).to(weight)

    def send_a_to_b(self, h_a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """h_a: [B, T_a, D_a] -> pooled latent thought packet z_a [B, K] & residual delta for Brain B [B, 1, D_b]."""
        pooled = self._last(h_a,self.a_to_bus)
        z = F.normalize(pooled @ self.a_to_bus, dim=-1)
        z_m = F.normalize(z @ self.bus_mix_a2b, dim=-1)
        delta_b = torch.tanh(self.gate_a2b) * 0.05 * (z_m @ self.bus_to_b)
        return (z_m, delta_b.unsqueeze(1))

    def send_b_to_a(self, h_b: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """h_b: [B, T_b, D_b] -> pooled latent critique/plan packet z_b [B, K] & residual delta for Brain A [B, 1, D_a]."""
        pooled = self._last(h_b,self.b_to_bus)
        z = F.normalize(pooled @ self.b_to_bus, dim=-1)
        z_m = F.normalize(z @ self.bus_mix_b2a, dim=-1)
        delta_a = torch.tanh(self.gate_b2a) * 0.05 * (z_m @ self.bus_to_a)
        return (z_m, delta_a.unsqueeze(1))
