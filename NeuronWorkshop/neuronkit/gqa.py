"""Direct, reversible widening of a grouped-query attention block.

For decoder blocks that infer the head count from the projection shape and
use unit-normalized Q and K, rotary positions, a per-channel squared query
scale, sigmoid output gates and a single shared L2 denominator. The caller
is responsible for verifying this architecture. This is not a drop-in
replacement for attention with a fixed cache width. Start a fresh cache.
"""

from __future__ import annotations
from contextlib import contextmanager
from dataclasses import dataclass, fields
import math
import torch
from torch import nn
from torch.nn import functional as F
from .graft import _require
from .systems import finite


@dataclass(frozen=True)
class HeadBank:
    q_proj: torch.Tensor
    k_proj: torch.Tensor
    v_proj: torch.Tensor
    gate_proj: torch.Tensor
    o_proj: torch.Tensor
    sqk: torch.Tensor
    s_gate: torch.Tensor

    def payload(self):
        return {t.name: getattr(self, t.name).detach().contiguous().clone() for t in fields(self)}


def _real(t):
    return isinstance(t, torch.Tensor) and t.is_floating_point() and finite(t)


class _Split(nn.Linear):
    """One parameter, two GEMMs. Keep legacy matrix shapes when new channels are quiet."""

    def __init__(self, weight, split, axis):
        super().__init__(weight.shape[1], weight.shape[0], bias=False, device="meta")
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.split = split
        self.axis = axis
        self.eval()

    def forward(self, x):
        w = self.weight
        s = self.split
        if self.axis == 0:
            bias = None if self.bias is None else self.bias[s:]
            return torch.cat((F.linear(x, w[:s]), F.linear(x, w[s:], bias)), dim=-1)
        return F.linear(x[..., :s].contiguous(), w[:, :s].contiguous()) + F.linear(
            x[..., s:].contiguous(), w[:, s:].contiguous()
        )


class _Joint(nn.Module):
    def __init__(self, eps, split):
        super().__init__()
        self.eps = eps
        self.split = split
        self.eval()

    def forward(self, x):
        a = x[..., : self.split].contiguous().float()
        b = x[..., self.split :].contiguous().float()
        scale = torch.rsqrt(
            a.square().sum(-1, keepdim=True) + b.square().sum(-1, keepdim=True) + self.eps
        )
        return torch.cat((a * scale, b * scale), dim=-1).to(x.dtype)


def _geometry(attention):
    a = attention
    _require(
        isinstance(a, nn.Module) and all(not m.training for m in a.modules()),
        "isolated eval attention required",
    )
    for item in fields(HeadBank):
        layer = getattr(a, item.name, None)
        if item.name.endswith("_proj"):
            _require(
                type(layer) is nn.Linear
                and layer.bias is None
                and not layer._forward_hooks
                and not layer._forward_pre_hooks,
                "expected plain unhooked bias-free projections",
            )
        else:
            _require(isinstance(layer, nn.Parameter), "missing attention scales")
    width = a.q_proj.in_features
    dim = getattr(a, "head_dim", None)
    g = getattr(a, "num_key_value_groups", None)
    norm = getattr(a, "attn_sub_norm", None)
    q = a.q_proj.out_features
    k = a.k_proj.out_features
    _require(
        type(dim) is int
        and dim > 0
        and type(g) is int
        and g > 0
        and k > 0
        and k % dim == 0
        and q == k * g
        and isinstance(norm, nn.Module)
        and not list(norm.parameters())
        and not list(norm.buffers())
        and not norm._forward_hooks
        and not norm._forward_pre_hooks
        and hasattr(norm, "eps")
        and math.isfinite(norm.eps)
        and norm.eps > 0,
        "expected dynamic grouped heads with parameter-free L2 normalization",
    )
    return width, dim, g, k // dim


def _shapes(width, dim, g, count):
    k = count * dim
    q = g * k
    return dict(
        q_proj=(q, width),
        k_proj=(k, width),
        v_proj=(k, width),
        gate_proj=(q, width),
        o_proj=(width, q),
        sqk=(q,),
        s_gate=(q,),
    )


@contextmanager
def append(attention, bank, *, tiled=True, max_bytes=1024**3, gate_bias=None):
    """Install actual wider matrices and scales for an isolated trial.

    The original objects are restored on normal exit and on exceptions.
    tiled=False uses one native projection per matrix. Compare precision
    with a zero-value group before testing an active one. Capture and
    discard caches entirely inside the scope. Never reuse prior caches.
    An optional learned gate_bias is a vector for the new gate rows.
    This adds a bias parameter, requiring a host that calls gate_proj
    as a module. The old rows receive no offset.
    """
    _require(
        isinstance(bank, HeadBank)
        and type(tiled) is bool
        and type(max_bytes) is int
        and max_bytes > 0,
        "expected a head bank, precision mode and budget",
    )
    w, d, g, old = _geometry(attention)
    _require(
        isinstance(bank.k_proj, torch.Tensor)
        and bank.k_proj.ndim == 2
        and len(bank.k_proj) > 0
        and len(bank.k_proj) % d == 0,
        "a whole key/value group is required",
    )
    count = len(bank.k_proj) // d
    shapes = _shapes(w, d, g, count)
    orig = _shapes(w, d, g, old)
    target = attention.q_proj.weight
    arrays = []
    request = 0
    for k, shape in shapes.items():
        obj = getattr(attention, k)
        base = obj.weight if k.endswith("_proj") else obj
        extra = getattr(bank, k)
        _require(
            base.shape == orig[k]
            and base.dtype == target.dtype
            and base.device == target.device
            and _real(base)
            and _real(extra)
            and extra.shape == shape,
            "invalid projection " + k,
        )
        arrays.append(base)
        request += (math.prod(shape) + base.numel()) * base.element_size()
    if gate_bias is not None:
        _require(_real(gate_bias) and gate_bias.shape == shapes["s_gate"], "invalid gate offsets")
        request += (orig["s_gate"][0] + gate_bias.numel()) * target.element_size()
    _require(request <= max_bytes, "widened parameters exceed budget")
    tags = [p.untyped_storage().data_ptr() for p in arrays]
    _require(len(set(tags)) == len(tags), "tied attention projections")
    new = {}
    for k, base in zip(shapes, arrays):
        dim = 1 if k == "o_proj" else 0
        extra = getattr(bank, k).detach().to(base)
        _require(finite(extra), "overflow on storage conversion")
        updated = torch.cat((base.detach(), extra), dim).contiguous()
        if k.endswith("_proj"):
            if tiled:
                value = _Split(updated, base.shape[dim], dim)
            else:
                value = nn.Linear(updated.size(1), updated.size(0), bias=False, device="meta")
                value.weight = nn.Parameter(updated, requires_grad=False)
                value.eval()
        else:
            value = nn.Parameter(updated, requires_grad=False)
        new[k] = value
    if gate_bias is not None:
        bias = gate_bias.detach().to(target)
        _require(finite(bias), "gate bias overflow")
        new["gate_proj"].bias = nn.Parameter(
            torch.cat((target.new_zeros(d * g * old), bias)), requires_grad=False
        )
    if tiled:
        new["attn_sub_norm"] = _Joint(attention.attn_sub_norm.eps, d * g * old)
    saved = {k: getattr(attention, k) for k in new}
    try:
        for k, t in new.items():
            setattr(attention, k, t)
        yield dict(
            query_heads=(old + count) * g,
            kv_heads=old + count,
            additional=count,
            bytes=request,
            tiled=tiled,
            offset=gate_bias is not None,
        )
    finally:
        for k, t in saved.items():
            setattr(attention, k, t)


@torch.no_grad()
def compile_group(
    keys,
    values,
    constant,
    trigger,
    out,
    *,
    head_dim,
    queries,
    sqk_scale,
    s_gate_scale,
    strength=26.0,
    amplitude=0.05,
    indices=None,
):
    """Wire learned role, value and phase directions into one KV group.

    keys and values have shape [hidden, roles]. A query head attends to
    one of the roles. A shared extra key coordinate uses the fitted constant
    direction for a background level. Only corresponding value coordinates
    reach the output matrix. out is [hidden, roles]. The expected scaling
    in the attention block is (sqk * sqk_scale)^2 / sqrt(head_dim), with
    a sigmoid gate scaled by (s_gate * s_gate_scale)^2.
    """
    _require(
        all(_real(t) and t.device == keys.device for t in (keys, values, constant, trigger, out))
        and keys.ndim == 2
        and keys.shape == values.shape == out.shape
        and constant.shape == trigger.shape == (len(keys),)
        and type(head_dim) is int
        and type(queries) is int
        and head_dim > 0
        and head_dim % 2 == 0
        and 1 <= keys.size(1) <= queries
        and keys.size(1) + 1 <= head_dim // 2
        and all(math.isfinite(v) and v > 0 for v in (strength, amplitude, sqk_scale, s_gate_scale)),
        "invalid role, head or scale specification",
    )
    w, r = keys.shape
    # With a conventional split-half RoPE these coordinates rotate slowly.
    if indices is None:
        indices = list(range(head_dim // 2 - r - 1, head_dim // 2))
    _require(
        isinstance(indices, (list, tuple))
        and len(indices) == r + 1
        and all(type(j) is int and 0 <= j < head_dim // 2 for j in indices)
        and len(set(indices)) == len(indices),
        "provide unique key channels plus one anchor",
    )

    def zeros(*shape):
        return torch.zeros(shape, dtype=torch.float32, device=keys.device)

    q = zeros(queries, head_dim, w)
    k = zeros(head_dim, w)
    v = zeros(head_dim, w)
    o = zeros(w, queries, head_dim)
    for j in range(r):
        k[indices[j]] = keys[:, j]
        v[j] = values[:, j] * amplitude
    k[indices[-1]] = constant
    for i in range(queries):
        j = i % r
        q[i, indices[j]] = trigger
        copies = (queries - 1 - j) // r + 1
        o[:, i, j] = out[:, j] / (amplitude * copies)
    gate = trigger.float()[None, :].expand(queries * head_dim, -1).contiguous()
    sqk = zeros(queries * head_dim).fill_(math.sqrt(strength * math.sqrt(head_dim)) / sqk_scale)
    s_gate = zeros(queries * head_dim).fill_(1.0 / s_gate_scale)
    bank = HeadBank(q.flatten(0, 1), k, v, gate, o.flatten(1), sqk, s_gate)
    _require(all(finite(getattr(bank, t.name)) for t in fields(bank)), "unstable projection")
    return bank
