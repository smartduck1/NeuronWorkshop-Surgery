"""Append inside an existing tiled MLP and retain all earlier channels.

A live model has an original tile and a smaller tile. Add new rows to
the first, preserve the earlier projection widths, and share one norm
across all populations. An optional neural interaction increases the
new signal when an old write opposes it. The original bank always has
unit multiplier before normalization. Evaluate absolute answer quality
afterwards. Shared normalization can still change every contribution.
"""

from __future__ import annotations
from contextlib import contextmanager
import math
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F
from .object_store import require
from .channel_report import arrays, audit
from .tiles import TiledMLP
from .width import widen
from .gqa import _Split


def _positive(x):
    return type(x) in (int, float) and math.isfinite(x) and x > 0.0


class Concordance(nn.Module):
    """Bound how far an older subpopulation deflects a new signal.

    Let u and v be their old and new writes. Express u as p*v plus a
    perpendicular component of length r*norm(v). The sum u+s*v is
    within atan(tangent) of v if s+p is positive and >= r/tangent.
    A second constraint requires s+p >= support. Use a gain from
    [minimum,maximum]. Fall back to minimum in the absence of v. The
    geometric condition can fail under clipping, finite arithmetic,
    additional channels, hooks or subsequent computation. Check .demand
    and .strength, then inspect downstream margins. Never look up a
    result token or group ID in the forward pass.
    """

    def __init__(
        self, *, tangent=0.5, support=0.75, minimum=1.0, maximum=8.0, max_bytes=256 * 1024**2
    ):
        super().__init__()
        require(
            all(_positive(a) for a in (tangent, support, minimum, maximum))
            and 1.0e-6 <= tangent <= 1.0e6
            and support <= 1.0e6
            and 1.0 <= minimum <= maximum <= 1.0e4
            and type(max_bytes) is int
            and max_bytes > 0,
            "invalid concordance settings",
        )
        self.tangent = float(tangent)
        self.support = float(support)
        self.minimum = float(minimum)
        self.maximum = float(maximum)
        self.max_bytes = max_bytes
        self.demand = nn.Identity()
        self.strength = nn.Identity()
        self.eval()

    def forward(self, old, new, columns):
        require(
            all(
                isinstance(v, torch.Tensor)
                and v.is_floating_point()
                and v.device == old.device
                and v.layout == torch.strided
                and not v.is_meta
                and v.numel()
                for v in (old, new, columns)
            )
            and old.ndim >= 2
            and old.shape[:-1] == new.shape[:-1]
            and columns.ndim == 2
            and columns.size(1) == old.size(-1) + new.size(-1),
            "invalid common projections",
        )
        k = old.size(-1)
        n = old.numel() // k
        q = columns.size(1)
        require(
            4 * (q * q * 4 + columns.numel() * 3 + n * (q * 12 + 48)) <= self.max_bytes,
            "concordance budget exceeded",
        )
        with torch.autocast(old.device.type, enabled=False):
            # A small Gram operator replaces pairwise writes in the full
            # hidden width. Recompute when called to respect live surgery.
            a = old.float()
            b = new.float()
            u = columns.float()
            gram = u.T @ u
            l = (F.linear(a, gram[:k, :k]) * a).sum(-1, keepdim=True).clamp_min(0.0)
            h = (F.linear(b, gram[k:, k:]) * b).sum(-1, keepdim=True).clamp_min(0.0)
            c = (F.linear(b, gram[:k, k:]) * a).sum(-1, keepdim=True)
            d = h.clamp_min(1.0e-24)
            p = c / d
            s = (l / d - p.square()).clamp_min(0.0)
            # Compute a square root only on positive values. Keep the
            # derivative finite for silent or collinear groups.
            r = torch.where(s > 0.0, s.clamp_min(1.0e-24).sqrt(), 0.0)
            wanted = (r / self.tangent).clamp_min(self.support) - p
            demand = self.demand(torch.where(h > 1.0e-24, wanted, self.minimum))
            gain = self.strength(demand.clamp(self.minimum, self.maximum))
            shifted = b * gain
            require(bool(torch.isfinite(shifted).all()), "nonfinite activity after amplification")
            return shifted


class Merge(nn.Module):
    """Expose the original and added activities for causal experiments.

    The number named old is a trailing subset of the original matrix.
    The complete matrix stays present. Existing projections, existing
    channels and the new channels share the same down projection.
    """

    def __init__(self, old, policy=None):
        super().__init__()
        require(
            type(old) is int
            and old >= 1
            and (policy is None or (isinstance(policy, nn.Module) and not policy.training)),
            "need a trailing group size and an optional evaluation policy",
        )
        self.old = old
        self.policy = policy
        self.earlier = nn.Identity()
        self.incoming = nn.Identity()
        self.used = nn.Identity()
        self.eval()

    def forward(self, left, right, columns):
        require(
            left.size(-1) >= self.old and columns.size(1) == left.size(-1) + right.size(-1),
            "unexpected merge geometry",
        )
        active = self.earlier(left[..., -self.old :])
        append = self.incoming(right)
        data = (
            append
            if self.policy is None
            else self.policy(active, append, columns[:, -(self.old + right.size(-1)) :])
        )
        return torch.cat((left[..., : -self.old], active), -1), self.used(data)


def _combined(self, x):
    m = self.original
    k = m.gate_proj.split
    g = m.gate_proj(x) * (m.suv_gate * m.suv_scale)
    u = m.up_proj(x) * (m.suv_up * m.suv_scale)
    a = m.act_fn(g[..., :k].contiguous()) * u[..., :k].contiguous()
    b = m.act_fn(g[..., k:].contiguous()) * u[..., k:].contiguous()
    a, b = self.coexist(a.float(), b.float(), m.down_proj.weight)
    gate = self.gate_proj(x) * (self.suv_gate * m.suv_scale)
    up = self.up_proj(x) * (self.suv_up * m.suv_scale)
    c = self.activity(m.act_fn(gate) * up).float()
    # Preserve the original reduction order before adding the new power.
    power = a.square().sum(-1, keepdim=True) + c.square().sum(-1, keepdim=True)
    power = power + b.square().sum(-1, keepdim=True)
    denom = torch.rsqrt(power + m.ffn_sub_norm.eps)
    both = torch.cat((a, b), dim=-1)
    return m.down_proj((both * denom).to(x.dtype)) + self.down_proj((c * denom).to(x.dtype))


@contextmanager
def append(block, parts, merge, *, owner=None, max_bytes=1024**3, audit_bytes=128 * 1024**2):
    """Temporary, isolated physical extension of an existing TiledMLP.

    Use an eval block with a stateless elementwise activation. Attach
    observers to linear projections only after entering. Hand the
    original width to downstream wiring to address the *new* channels.
    The context validates stored values before and after the trial,
    rejects zeroed new rows, and restores the old objects even on error.
    The host must be exclusively owned with no concurrent operations.
    """
    names = ("gate_proj", "up_proj", "down_proj")
    require(
        type(block) is TiledMLP
        and block.legacy is None
        and not hasattr(block, "coexist")
        and "forward" not in vars(block)
        and not hasattr(block, "_old_width")
        and isinstance(merge, Merge)
        and all(not m.training for m in (*block.modules(), *merge.modules()))
        and not set(block.modules()).intersection(merge.modules())
        and all(
            not getattr(block.original, k)._forward_hooks
            and not getattr(block.original, k)._forward_pre_hooks
            for k in names
        )
        and block.original.gate_proj.out_features >= merge.old,
        "expected isolated, unextended two-tile eval block and a separate merge",
    )
    m = block.original
    before = arrays(m)
    k = len(before[0])
    items = []
    with widen({m: parts}, owner=owner, max_bytes=max_bytes):
        proof = audit(m, before=before, max_bytes=audit_bytes).require_addition()
        method = MethodType(_combined, block)
        try:
            for name in names:
                source = getattr(m, name)
                layer = _Split(source.weight, k, int(name == "down_proj"))
                layer.weight = source.weight
                items.append((name, source, layer))
                setattr(m, name, layer)
            block.add_module("coexist", merge)
            block.forward = method
            yield proof
        finally:
            ok = getattr(block, "coexist", None) is merge and vars(block).get("forward") is method
            if "forward" in vars(block):
                del block.forward
            if hasattr(block, "coexist"):
                del block.coexist
            for name, source, layer in reversed(items):
                ok = (
                    ok
                    and getattr(m, name, None) is layer
                    and getattr(layer, "weight", None) is source.weight
                )
                setattr(m, name, source)
            require(ok, "projection or forward drift during joint trial")
            audit(m, before=before, max_bytes=audit_bytes).require_addition()
