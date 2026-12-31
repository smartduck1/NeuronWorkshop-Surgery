"""Study a repeated-core calculator graft with a small reference model."""

from __future__ import annotations


from typing import List, Optional

import torch

import torch.nn as nn

import torch.nn.functional as F


from .wsp_calc import InklingLoop3xALU, LoopedWeightALU

INKLING_PRELUDE = tuple(range(0, 6))

INKLING_LOOP_CORE = tuple(range(6, 18))

INKLING_CODA = tuple(range(18, 24))

INKLING_LOOP_COUNTS = {i: 3 if i in INKLING_LOOP_CORE else 1 for i in range(24)}


class InklingLoopLayerImplant(nn.Module):
    """Run a calculator over repeated calls to a caller-selected module.

    The three-step circuit can spread its steps over one or more host visits.
    Projection into the last token is an explicit runtime experiment. This
    class leaves the host parameters untouched and can be detached.
    """

    def __init__(self, hidden_size: int = 2304, mode: str = "native_3x", *,
                 visits=3, gain=0.001, basis=None, seed=20261201):
        super().__init__()
        self.hidden_size = hidden_size
        self.mode = mode
        self.alu3 = InklingLoop3xALU()
        self.alu27 = LoopedWeightALU(num_loops=27)
        calc_dim = self.alu3.H if mode == "native_3x" else self.alu27.H
        import math
        if (type(visits)is not int or visits<1 or hidden_size<calc_dim or
            not math.isfinite(gain) or mode not in ("native_3x","extended_27","full_27","alu27")):
            raise ValueError("Check visit count, gain, mode and hidden width")
        self.visits=visits
        self.gain=gain
        if basis is None:
            g=torch.Generator().manual_seed(seed)
            q_basis,_=torch.linalg.qr(torch.randn(hidden_size,calc_dim,generator=g),mode="reduced")
        else:
            q_basis=basis.detach().float().clone()
            if (q_basis.shape!=(hidden_size,calc_dim) or
                not torch.allclose(q_basis.T@q_basis,torch.eye(calc_dim,device=q_basis.device),atol=1.e-5)):
                raise ValueError("Supply orthonormal columns")
        self.register_buffer("Q_subspace", q_basis)
        self._loop_pass_idx = 0
        self._active_gate = 0.0
        self._calc_state: Optional[torch.Tensor] = None
        self.last_result_state: Optional[torch.Tensor] = None
        self._hooks: List[torch.utils.hooks.RemovableHandle] = []

    def arm_for_token(self, calc_state: Optional[torch.Tensor]) -> None:
        """Arm the loop implant before a forward pass (None -> dormant gate = 0.0!)."""
        self._loop_pass_idx = 0
        self.last_result_state = None
        if calc_state is None:
            self._active_gate = 0.0
            self._calc_state = None
        else:
            if (calc_state.ndim not in (1,2) or calc_state.shape[-1]!=self.Q_subspace.shape[1]
                or not torch.isfinite(calc_state).all()):
                raise ValueError("Provide a register vector or batch")
            self._active_gate = 1.0
            self._calc_state = calc_state.clone()

    def _layer17_post_hook(self, _module: nn.Module, _inp, output):
        """Perform the required shared updates across this visit schedule."""
        if not self._active_gate or self._calc_state is None or self._loop_pass_idx>=self.visits:
            return output
        hs=output[0]if isinstance(output,tuple)else output
        if hs.ndim not in (2,3)or hs.size(-1)!=self.hidden_size or not hs.is_floating_point():
            raise ValueError("Expected [batch, hidden] or [batch, tokens, hidden]")
        if self._calc_state.ndim==2 and self._calc_state.shape[0]!=hs.shape[0]:
            raise ValueError("Supply one register state per batch row")
        i=self._loop_pass_idx
        self._loop_pass_idx+=1
        alu=self.alu3 if self.mode=="native_3x"else self.alu27
        device=next(alu.parameters()).device
        st=self._calc_state.to(device=device,dtype=torch.float32)
        if self.mode=="native_3x":
            for _ in range(i*3//self.visits,(i+1)*3//self.visits):
                st=st+self.alu3.down(F.relu(self.alu3.up(st)))
        elif i+1==self.visits:
            st=self.alu27(st)
        self._calc_state=st
        if i+1==self.visits:
            self.last_result_state=st
            q=self.Q_subspace.to(device=hs.device,dtype=torch.float32)
            delta=(self.gain*(st.to(hs.device).float()@q.T)).to(hs.dtype)
            if not torch.isfinite(delta).all():raise ValueError("Invalid projected state")
            hs=hs.clone()
            if hs.ndim==3:hs[:,-1,:]+=delta
            else:hs+=delta
        return (hs,) + output[1:] if isinstance(output, tuple) else hs

    def attach(self, loop_exit_module: nn.Module) -> None:
        self.detach()
        self._hooks.append(loop_exit_module.register_forward_hook(self._layer17_post_hook))

    def detach(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()


class _TwinBlock(nn.Module):
    def __init__(self, d: int, ff: int):
        super().__init__()
        self.norm1 = nn.RMSNorm(d)
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d // 2, bias=False)
        self.v_proj = nn.Linear(d, d // 2, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.norm2 = nn.RMSNorm(d)
        self.gate_proj = nn.Linear(d, ff, bias=False)
        self.up_proj = nn.Linear(d, ff, bias=False)
        self.down_proj = nn.Linear(ff, d, bias=False)
        self.loop_mlp_gain = nn.Parameter(torch.ones(d) * 0.25)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        b, s, d = h.shape
        q = self.q_proj(h).view(b, s, 4, d // 4).transpose(1, 2)
        k = self.k_proj(h).view(b, s, 2, d // 4).repeat_interleave(2, dim=2).transpose(1, 2)
        v = self.v_proj(h).view(b, s, 2, d // 4).repeat_interleave(2, dim=2).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn = attn.transpose(1, 2).contiguous().view(b, s, d)
        x = x + 0.1 * self.o_proj(attn)
        h2 = self.norm2(x)
        mlp = self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x + self.loop_mlp_gain * mlp


class MockInkling2LoopModel(nn.Module):
    """Small grouped-attention fixture with a configurable repeated span.

    Defaults reproduce a legacy research schedule. The fixture has randomly
    initialized weights and does not approximate the quality of a trained model.
    """

    def __init__(self, vocab_size: int = 256, hidden_size: int = 256, ff_size: int = 512,
                 *, layer_count=24, span=(6,18), visits=3):
        super().__init__()
        self.hidden_size = hidden_size
        start,end=span
        if (any(type(i)is not int for i in (layer_count,start,end,visits)) or
            not 0<=start<end<=layer_count or visits<1 or hidden_size%4):
            raise ValueError("Check the half-open loop span, visits and grouped attention width")
        self.span=span
        self.visits=visits
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList([_TwinBlock(hidden_size, ff_size) for _ in range(layer_count)])
        self.norm = nn.RMSNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed(input_ids)
        for i in range(self.span[0]):
            x = self.layers[i](x)
        for _loop in range(self.visits):
            for i in range(*self.span):
                x = self.layers[i](x)
        for i in range(self.span[1],len(self.layers)):
            x = self.layers[i](x)
        return self.lm_head(self.norm(x))
