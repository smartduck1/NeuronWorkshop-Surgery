"""Precision control for physically widened, unit-normalized gated MLPs."""

from contextlib import contextmanager
import torch
from torch import nn
from .graft import _require


class TiledMLP(nn.Module):
    """Two tiles of the same MLP. Every channel competes for the same L2 budget.
    The first tile keeps the old kernel shapes even if the new channels are quiet.
    Compatible with bias-free unit-normalized MLPs with channel multipliers.
    """

    def __init__(self, mlp, gate, up, down, gate_scale, up_scale, *, legacy=None):
        super().__init__()
        _require(
            not mlp.training
            and all(
                isinstance(layer, nn.Linear) and layer.bias is None
                for layer in (mlp.gate_proj, mlp.up_proj, mlp.down_proj)
            ),
            "expected bias-free inference MLP",
        )
        D = mlp.gate_proj.in_features
        n = mlp.gate_proj.out_features
        _require(
            "forward" not in vars(mlp) or legacy is not None,
            "custom forward needs an explicit compatible bank policy",
        )
        if legacy is not None:
            _require(
                type(legacy) is tuple
                and len(legacy) == 2
                and all(type(k) is int and k > 0 for k in legacy)
                and legacy[0] < n
                and (n - legacy[0]) % legacy[1] == 0,
                "invalid pre-existing banks",
            )
        self.legacy = legacy
        R = gate.size(0)
        _require(
            R > 0 and hasattr(mlp.ffn_sub_norm, "eps") and mlp.ffn_sub_norm.eps > 0,
            "invalid tile or norm",
        )
        arrays = (gate, up, down, gate_scale, up_scale)
        for t, shape in zip(arrays, [(R, D), (R, D), (D, R), (R,), (R,)]):
            _require(
                t.shape == shape and t.is_floating_point() and torch.isfinite(t).all(),
                "invalid tile tensor",
            )
        self.original = mlp

        def weights(t):
            a = t.detach().to(mlp.gate_proj.weight).contiguous().clone()
            _require(torch.isfinite(a).all(), "tile overflow")
            return nn.Parameter(a, requires_grad=False)

        def linear(t):
            out = nn.Linear(t.size(1), t.size(0), bias=False, device="meta")
            out.weight = weights(t)
            return out

        self.gate_proj = linear(gate)
        self.up_proj = linear(up)
        self.down_proj = linear(down)
        self.suv_gate = weights(gate_scale)
        self.suv_up = weights(up_scale)
        # Pure identity unless a temporary diagnostic hook is installed.
        # This point is upstream of the shared normalization and the merge.
        self.activity = nn.Identity()
        self.eval()

    def forward(self, x):
        m = self.original

        def activity(tile):
            gate = tile.gate_proj(x) * (tile.suv_gate * m.suv_scale)
            up = tile.up_proj(x) * (tile.suv_up * m.suv_scale)
            cut = getattr(self, "_old_width", None)
            if cut is not None and tile is self:
                # Some kernels use different elementary functions on the
                # vector body and scalar tail, even on a contiguous tensor.
                # Preserve the old activation shape as well as its GEMMs.
                old = m.act_fn(gate[..., :cut].contiguous())
                new = m.act_fn(gate[..., cut:].contiguous())
                return torch.cat((old, new), dim=-1) * up
            return m.act_fn(gate) * up

        if self.legacy is not None:
            return self._banked(x, activity)
        a, b = activity(m).float(), self.activity(activity(self)).float()
        return self._combine(a, b, x.dtype, m.down_proj)

    def _banked(self, x, activity):
        """Keep legacy full and narrow reductions, including mixed rows.

        Only for an existing rule that uses the full earlier width when
        any legacy bank has positive mean gate drive. This decision never
        depends on channels being appended in the current operation.
        """
        from torch.nn.functional import linear

        n, groups = self.legacy
        m = self.original
        drive = linear(x, m.gate_proj.weight[n:]) * (m.suv_gate[n:] * m.suv_scale)
        active = drive.float().unflatten(-1, (groups, -1)).mean(-1).amax(-1, keepdim=True) > 0
        b = self.activity(activity(self)).float()
        if active.all():
            return self._combine(activity(m).float(), b, x.dtype, m.down_proj)
        g = linear(x, m.gate_proj.weight[:n]) * (m.suv_gate[:n] * m.suv_scale)
        u = linear(x, m.up_proj.weight[:n]) * (m.suv_up[:n] * m.suv_scale)
        a = (m.act_fn(g) * u).float()

        def narrow(y):
            return linear(y, m.down_proj.weight[:, :n].contiguous())

        short = self._combine(a, b, x.dtype, narrow)
        if not active.any():
            return short
        full = self._combine(activity(m).float(), b, x.dtype, m.down_proj)
        return torch.where(active, full, short)

    def _combine(self, a, b, dtype, project):
        m = self.original
        cut = getattr(self, "_old_width", None)
        base_power = a.square().sum(-1, keepdim=True)
        if cut is None:
            power = base_power + b.square().sum(-1, keepdim=True)
        else:
            power = base_power + b[..., :cut].contiguous().square().sum(-1, keepdim=True)
            power += b[..., cut:].contiguous().square().sum(-1, keepdim=True)
        denom = torch.rsqrt(power + m.ffn_sub_norm.eps)
        return project((a * denom).to(dtype)) + self.down_proj((b * denom).to(dtype))


@contextmanager
def tiled(layers, edits, *, legacy=None):
    """Map block indices to the five appended row/column tensors in constructor order.

    legacy maps block index to (prior narrow width, bank count) for a
    compatible earlier positive-mean gate policy only. Always compare
    numerical behavior on the actual host, including silent and mixed rows.
    """
    _require(
        len(edits) > 0 and all(type(i) is int and 0 <= i < len(layers) for i in edits),
        "unknown layer",
    )
    bank = {} if legacy is None else legacy
    _require(isinstance(bank, dict) and set(bank) <= set(edits), "invalid bank mapping")
    old = {i: layers[i].mlp for i in edits}
    new = {i: TiledMLP(old[i], *parts, legacy=bank.get(i)) for i, parts in edits.items()}
    try:
        for i, m in new.items():
            layers[i].mlp = m
        yield new
    finally:
        for i, m in old.items():
            layers[i].mlp = m


@contextmanager
def extend(tiles, *, owner=None, max_bytes=1024**3):
    """Physically append to a running TiledMLP without changing its older GEMM shapes.

    Keys are the live TiledMLP modules. Supply the same five tensors as
    tiled(). A further set of new neurons shares the norm with both earlier
    populations. The parameters inside the edit remain single matrices.
    A diagnostic hook on activity observes all appended channels. Attach
    linear projection hooks only inside the scope. No nesting on the same
    layer. As always, run a silent control on the actual hardware.
    """
    from .width import widen
    from .gqa import _Split

    _require(isinstance(tiles, dict) and tiles, "empty tile map")
    names = ("gate_proj", "up_proj", "down_proj")
    cuts = {}
    for block in tiles:
        _require(
            isinstance(block, TiledMLP)
            and not hasattr(block, "_old_width")
            and all(
                not getattr(block, k)._forward_hooks and not getattr(block, k)._forward_pre_hooks
                for k in names
            ),
            "expected an unextended tile and unhooked projections",
        )
        cuts[block] = block.gate_proj.out_features
    originals = []
    with widen(tiles, owner=owner, max_bytes=max_bytes):
        try:
            for block, cut in cuts.items():
                block._old_width = cut
                for k in names:
                    layer = getattr(block, k)
                    wide = _Split(layer.weight, cut, int(k == "down_proj"))
                    wide.weight = layer.weight
                    originals.append((block, k, layer, wide, layer.weight))
                    setattr(block, k, wide)
            yield tiles
        finally:
            ok = True
            for block, k, old, new, weight in reversed(originals):
                ok = (
                    ok and getattr(block, k, None) is new and getattr(new, "weight", None) is weight
                )
                setattr(block, k, old)
            for block, cut in cuts.items():
                if hasattr(block, "_old_width"):
                    ok = ok and block._old_width == cut
                    del block._old_width
            _require(ok, "projection or width drift during tiled edit")
