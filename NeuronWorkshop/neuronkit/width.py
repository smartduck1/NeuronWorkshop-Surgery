"""Temporarily append real gated MLP channels with exact object rollback.

No truncation or reconstruction on exit. An enclosing transaction can
depend on parameter identity, including its device storage and hooks.
A wider native kernel can affect rounding even when the extra rows are
zero. Test the silent control or use tiles.tiled where appropriate.
"""

from __future__ import annotations
from contextlib import contextmanager
import torch
from torch import nn
from .graft import _require, _overlap
from .systems import finite

_KEYS = ("gate_proj.weight", "up_proj.weight", "down_proj.weight", "suv_gate", "suv_up")


def exchange(owner, blocks):
    """Stage a fixed-width alternative to widen().

    blocks maps a full MLP path to (indices, parts) in the same order as
    widen. Use an empty path for owner itself. Old activations at those
    indices are replaced, so check for lost capabilities. Returns Surgery
    for trial(), changes() or a reversible archive. No hooks or copies of
    the full layer are installed.
    """
    from .graft import Surgery, _ids

    _require(
        isinstance(owner, nn.Module) and not owner.training and isinstance(blocks, dict) and blocks,
        "need an eval owner and at least one layer",
    )
    plan = Surgery(owner)
    for key, spec in blocks.items():
        _require(
            type(key) is str and type(spec) in (list, tuple) and len(spec) == 2,
            "expected path to slots and parts",
        )
        layer = owner.get_submodule(key)
        chosen, parts = spec
        updates, _ = _plan(layer, parts)
        idx = _ids(chosen, layer.gate_proj.out_features)
        _require(len(idx) == len(parts[0]), "replacement count differs from slot count")
        for name, (_, _, _, t, axis) in zip(_KEYS, updates):
            plan.stage((key + "." if key else "") + name, axis, idx, t)
    return plan


def _plan(mlp, parts):
    _require(
        isinstance(mlp, nn.Module)
        and not any(m.training for m in mlp.modules())
        and isinstance(parts, (tuple, list))
        and len(parts) in (3, 5),
        "expected eval MLP and three or five tensors",
    )
    count = len(parts)
    _require(
        all(isinstance(t, torch.Tensor) and t.is_floating_point() and finite(t) for t in parts)
        and all((getattr(mlp, k, None) is not None) == (count == 5) for k in _KEYS[3:]),
        "invalid columns or missing scales",
    )
    layers = [getattr(mlp, k.split(".")[0], None) for k in _KEYS[:3]]
    _require(
        all(type(layer) is nn.Linear and layer.bias is None for layer in layers)
        and len(set(map(id, layers))) == 3,
        "expected independent bias-free Linear layers",
    )
    n = layers[0].out_features
    _require(
        n > 0
        and getattr(mlp, "intermediate_size", n) == n
        and n == layers[1].out_features == layers[2].in_features
        and layers[0].in_features == layers[1].in_features
        and parts[0].ndim == 2
        and len(parts[0]) > 0,
        "wrong width",
    )
    r = len(parts[0])
    updates = []
    for i, t in enumerate(parts):
        parent, key = (layers[i], "weight") if i < 3 else (mlp, _KEYS[i])
        old = getattr(parent, key)
        expected = (parent.out_features, parent.in_features) if i < 3 else (n,)
        axis = int(i == 2)
        shape = list(expected)
        shape[axis] = r
        _require(
            isinstance(old, nn.Parameter)
            and old.is_floating_point()
            and not old.is_meta
            and old.layout == torch.strided
            and tuple(old.shape) == expected
            and list(t.shape) == shape,
            "wrong parameter geometry",
        )
        updates.append((parent, key, old, t, axis))
    widths = [
        (l, "in_features" if i == 2 else "out_features", n, n + r) for i, l in enumerate(layers)
    ]
    if hasattr(mlp, "intermediate_size"):
        widths.append((mlp, "intermediate_size", n, n + r))
    return updates, widths


@contextmanager
def widen(blocks, *, max_bytes=1024**3, owner=None):
    """Map each MLP module to (gate, up, down[, gate_scale, up_scale]).

    The first two tensors append rows and the third appends columns.
    Common inner width and scalar-per-channel scales are required. Pass
    owner=model to reject aliases across other blocks, shared parameters
    and buffers. max_bytes covers new parameter storage. Call only from
    a single isolated evaluation thread. Do not keep external references
    to modified objects or install a persistent optimizer inside the scope.
    """
    _require(
        isinstance(blocks, dict)
        and blocks
        and type(max_bytes) is int
        and max_bytes > 0
        and (owner is None or isinstance(owner, nn.Module)),
        "invalid blocks or budget",
    )
    updates = []
    sizes = []
    for layer, parts in blocks.items():
        spec, meta = _plan(layer, parts)
        updates.extend(spec)
        sizes.extend(meta)
    modules = [owner] if owner is not None else list(blocks)
    # remove_duplicate=False matters for tied parameters and duplicate paths.
    all_values = [
        v
        for m in modules
        for items in (
            m.named_parameters(remove_duplicate=False),
            m.named_buffers(remove_duplicate=False),
        )
        for _, v in items
    ]
    total = 0
    for _, _, old, t, _ in updates:
        _require(
            sum(_overlap(old, v) for v in all_values) == 1 and any(old is v for v in all_values),
            "unowned or shared storage",
        )
        total += (old.numel() + t.numel()) * old.element_size()
    _require(total <= max_bytes, "wider weights exceed budget")
    replacements = []
    with torch.no_grad():
        for target, k, old, t, axis in updates:
            piece = t.detach().to(old)
            _require(finite(piece), "append overflow")
            new = nn.Parameter(torch.cat([old, piece], axis).contiguous(), requires_grad=False)
            replacements.append((target, k, old, new))
    used = []
    try:
        for obj, key, initial, value in replacements + sizes:
            used.append((obj, key, initial, value))
            setattr(obj, key, value)
        yield blocks
    finally:
        problems = []
        for obj, key, initial, value in reversed(used):
            try:
                current = getattr(obj, key, None)
                matched = current is value if isinstance(value, nn.Parameter) else current == value
                setattr(obj, key, initial)
                restored = getattr(obj, key)
                verified = (
                    restored is initial
                    if isinstance(initial, nn.Parameter)
                    else restored == initial
                )
                if not matched or not verified:
                    problems.append(key)
            except Exception as exc:
                problems.append(key + " (" + type(exc).__name__ + ")")
        _require(not problems, "widening drift or failed rollback at " + ", ".join(problems))
