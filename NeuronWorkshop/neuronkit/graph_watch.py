"""Check that a temporary surgery restored forward paths and hook order.

Take a process-local receipt before installing an edit. Check it after all
inner cleanup has finished. The receipt keeps strong references. Release
it when the trial ends. Pair it with campaign.restored for tensor bytes.
Arbitrary external state, closures, global hooks and caches are outside
the scope of this local module inventory.
"""

from __future__ import annotations
from dataclasses import dataclass
from inspect import getattr_static
from contextlib import contextmanager
from torch import nn
from .object_store import require


_HOOKS = (
    "_forward_pre_hooks",
    "_forward_pre_hooks_with_kwargs",
    "_forward_hooks",
    "_forward_hooks_with_kwargs",
    "_forward_hooks_always_called",
    "_backward_pre_hooks",
    "_backward_hooks",
    "_state_dict_hooks",
    "_state_dict_pre_hooks",
    "_load_state_dict_pre_hooks",
    "_load_state_dict_post_hooks",
)
_ABSENT = object()


def _inventory(model, limit):
    require(
        isinstance(model, nn.Module) and type(limit) is int and limit > 0,
        "need a model and positive inventory limit",
    )
    rows = {}
    budget = 0
    # Include duplicate names. A tied submodule can become untied without
    # changing the value of any parameter on the forward path.
    active = set()
    todo = [("", model, False)]
    while todo:
        path, m, leaving = todo.pop()
        if leaving:
            active.remove(id(m))
            continue
        require(id(m) not in active, "cycle in module registration")
        active.add(id(m))
        todo.append((path, m, True))
        budget += 1 + len(m._modules)
        require(budget <= limit, "module inventory exceeds limit")
        records = []
        for field in _HOOKS:
            table = vars(m).get(field, {})
            budget += len(table)
            require(budget <= limit, "hook inventory exceeds limit")
            records.append((field, tuple(table.items())))
        objects = (
            m,
            type(m),
            getattr_static(m, "forward", _ABSENT),
            getattr_static(m, "__call__", _ABSENT),
            vars(m).get("_compiled_call_impl", _ABSENT),
            m.training,
        )
        fields = ("module", "type", "forward", "call", "compiled", "training")
        rows[path] = (
            tuple(zip(fields, objects)),
            tuple(records),
            tuple(m._modules),
            frozenset(m._non_persistent_buffers_set),
        )
        for name, child in reversed(tuple(m._modules.items())):
            if child is not None:
                require(isinstance(child, nn.Module), "bad child module")
                todo.append((path + "." + name if path else name, child, False))
    return rows


@dataclass(frozen=True, repr=False)
class Graph:
    _rows: dict
    _limit: int

    def compare(self, model):
        """Return changed sites in traversal order and a reason for each."""
        now = _inventory(model, self._limit)
        differences = {}
        for name, prior in self._rows.items():
            label = name if name else "<root>"
            if name not in now:
                differences[label] = ["removed"]
                continue
            left, hook, children, temporary = prior
            right, current, names, flags = now[name]
            changed = [
                what for (what, old), (_, new) in zip(left, right, strict=True) if old is not new
            ]
            if children != names:
                changed.append("registration order")
            if temporary != flags:
                changed.append("buffer persistence")
            for (field, values), (_, fresh) in zip(hook, current, strict=True):
                if len(values) != len(fresh) or any(
                    i != j or a is not b for (i, a), (j, b) in zip(values, fresh)
                ):
                    changed.append(field)
            if changed:
                differences[label] = changed
        for name in now:
            if name not in self._rows:
                differences[name] = ["added"]
        return differences

    def require_same(self, model):
        """Refuse to accept a stage with unexpected local execution state."""
        changes = self.compare(model)
        require(
            not changes,
            "unrestored graph at "
            + ", ".join(k + " (" + "/".join(v) + ")" for k, v in list(changes.items())[:8]),
        )
        return self


def capture(model, *, limit=1000000):
    """Record module identities, call targets, mode, hooks and buffer flags."""
    return Graph(_inventory(model, limit), limit)


@contextmanager
def unchanged(model, *, limit=1000000):
    """Check state on normal return and when inner code raises. No auto-detach."""
    mark = capture(model, limit=limit)
    try:
        yield mark
    finally:
        mark.require_same(model)
