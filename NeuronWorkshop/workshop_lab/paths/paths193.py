"""Test targeted PyTorch weight changes and compare outputs for numerical parity."""
from __future__ import annotations
from workshop_core.common import require as need
import torch
from dataclasses import dataclass
from math import isfinite

def parity(a, b, u, v):
    need(set(a) == set(u), 'different trace keys')
    diff = max((float((a[k] - u[k]).abs().max()) for k in u))
    lg = float((v - b).abs().max())
    need(diff == 0 and lg == 0, 'recompute mismatch')
    return dict(state_error=diff, logit_error=lg)

@dataclass(frozen=True)
class WeightEdit:
    layer: int
    row: int
    column: int
    delta: float

    def __post_init__(self):
        need(all(type(i)is int and i>=0 for i in (self.layer,self.row,self.column))and isfinite(self.delta) and self.delta!=0,"Invalid element edit")

    def value(self,m,*,path=None,blocks=None,projection="mlp.down_proj"):
        """Pass a dense tensor directly, provide a formatted module path or discover blocks."""
        if isinstance(m,torch.Tensor):weight=m
        elif path:
            obj=m.get_submodule(path.format(layer=self.layer))
            weight=obj.weight
        else:
            from wsp_tools.backbones import _find_layers
            stack,_=_find_layers(m,blocks)
            need(self.layer<len(stack),"No such layer")
            weight=stack[self.layer].get_submodule(projection).weight
        need(weight.ndim==2 and self.row<weight.shape[0] and self.column<weight.shape[1]
             and weight.is_floating_point() and not weight.is_meta,"Invalid dense coordinate")
        old=weight[self.row,self.column].detach()
        new = (old.double() + self.delta).to(old.dtype)
        need(torch.isfinite(new) and old != new, 'nonrepresentable change')
        return (new, new.double() - old.double())

    @staticmethod
    def parse(code):
        j, r, c, d = code.split(',')
        return WeightEdit(int(j), int(r), int(c), float(d))

__all__ = ['WeightEdit', 'parity']
