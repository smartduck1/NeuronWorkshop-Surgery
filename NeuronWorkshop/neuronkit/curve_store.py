"""Save a calibrated activation line without the original wide hidden states.

Treat the data as private. Scores, acceptance sets, groups and projected
moments still describe your calibration examples. Keep a trusted receipt
outside the store. Checksums detect changes, they cannot authenticate
who produced the numbers or infer whether your layout IDs are truthful.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256

import torch
from safetensors.torch import load, save

from .corridor import select
from .curves import Line, Scan, _validate
from .object_store import Objects, require, token, canonical
from .ranking import _accept
from .readout import fingerprint

_LINE = ("base", "anchor", "step", "q", "scale")
_FIELDS = set(_LINE) | {"decision", "case", "accepted"}
_LIMIT = 512 * 1024**2


def edit_id(parts, *, model, path, endpoint=1.0):
    """Hash an ordered weight change and identify the frozen host and operation.

    Use a model content digest for model. Specify the layer, activation,
    normalizations, scale convention and read directions in path or bind
    their tensors in parts. Every layout in an analysis uses the same ID.
    """
    require(
        isinstance(parts, (list, tuple))
        and parts
        and all(
            isinstance(t, torch.Tensor)
            and t.numel()
            and t.layout == torch.strided
            and not t.is_meta
            for t in parts
        )
        and type(path) is str
        and path.strip()
        and type(endpoint) in (int, float)
        and endpoint > 0,
        "invalid edit description",
    )
    return sha256(
        canonical(
            dict(parts=fingerprint(*parts), model=token(model), path=path, endpoint=float(endpoint))
        )
    ).hexdigest()


@dataclass(frozen=True)
class Panel:
    line: Line
    decision: torch.Tensor
    case: torch.Tensor
    accepted: torch.Tensor
    binding: str
    edit: str
    digest: str

    def _content(self):
        return {k: getattr(self.line, k) for k in _LINE} | dict(
            decision=self.decision, case=self.case, accepted=self.accepted
        )

    def check(self):
        token(self.edit)
        token(self.binding)
        require(isinstance(self.line, Line), "invalid line")
        _validate(self.line)
        n = self.line.base.size(0)
        require(
            all(
                isinstance(t, torch.Tensor)
                and t.dtype == torch.long
                and t.shape == (n,)
                and t.device == self.line.base.device
                for t in (self.decision, self.case)
            )
            and (self.decision[1:] > self.decision[:-1]).all(),
            "need sorted unique decision IDs",
        )
        require(
            isinstance(self.accepted, torch.Tensor) and self.accepted.dtype == torch.bool,
            "bad labels",
        )
        _accept(self.accepted, self.line.base)
        require(
            self.digest == _digest(self._content(), self.edit, self.binding),
            "calibration changed after capture",
        )
        return self

    def rows(self, *, steps=4096, margin=0.0, max_bytes=_LIMIT):
        """Use explicit decision IDs, preserving their association with groups."""
        self.check()
        t = self.line.scan(self.accepted, steps=steps, margin=margin, max_bytes=max_bytes)
        return Scan(t.steps, tuple(self.decision.tolist()), t.runs, t.must, t.before, t.stats)


def _digest(data, edit, binding):
    checksum = fingerprint(*(data[k] for k in sorted(_FIELDS)))
    return sha256(
        canonical(dict(edit=token(edit), binding=token(binding), data=checksum))
    ).hexdigest()


@torch.no_grad()
def capture(line, accepted, *, decision, case, binding, edit, max_bytes=_LIMIT):
    """Bind a Line to stable decision and case IDs. IDs need not be contiguous.

    Use rollout_store.identity to bind the ordered inputs and settings of
    this capture. Use edit_id for the shared proposal. IDs must identify
    the same decision across layouts, even if rows arrive in a different
    order. Capture stays on the input device. Disk restores to CPU.
    """
    token(binding)
    token(edit)
    require(isinstance(line, Line) and type(max_bytes) is int and max_bytes > 0, "invalid capture")
    _validate(line)
    n, c = line.base.shape
    require(8 * n * (24 + 6 * c) <= max_bytes, "panel exceeds capture budget")
    require(
        all(
            isinstance(t, torch.Tensor)
            and t.dtype == torch.long
            and t.shape == (n,)
            and t.device == line.base.device
            for t in (decision, case)
        ),
        "invalid IDs",
    )
    accepted = _accept(accepted, line.base)
    index = decision.argsort()
    packed = {k: getattr(line, k)[index] for k in _LINE}
    tensors = dict(decision=decision[index], case=case[index], accepted=accepted[index])
    return Panel(
        Line(**packed),
        **tensors,
        binding=binding,
        edit=edit,
        digest=_digest(packed | tensors, edit, binding),
    ).check()


@torch.no_grad()
def store(panel, directory, *, max_bytes=_LIMIT):
    """Commit to a fresh directory. max_bytes controls serialized object size."""
    require(
        isinstance(panel, Panel) and type(max_bytes) is int and max_bytes >= 256,
        "bad store settings",
    )
    data = panel.check()._content()
    require(
        sum(t.numel() * t.element_size() for t in data.values()) < max_bytes,
        "panel exceeds size limit",
    )
    blob = save({k: t.detach().cpu().contiguous() for k, t in data.items()})
    require(len(blob) <= max_bytes, "object exceeds limit")
    db = Objects(directory, create=True, limit=max_bytes)
    with db.exclusive():
        key = db.save(
            dict(
                kind="curve-1",
                binding=panel.binding,
                edit=panel.edit,
                digest=panel.digest,
                object=db.write(blob),
            )
        )
        db.publish(key, None)
        require(db.head() == key, "failed to publish panel")
    return key


@torch.no_grad()
def restore(directory, *, receipt, binding, edit, max_bytes=_LIMIT):
    """Trusted receipt and expected input/edit bindings are mandatory."""
    db = Objects(directory, limit=max_bytes)
    require(db.head() == token(receipt), "snapshot pointer changed")
    record = db.record(receipt)
    require(
        set(record) == {"kind", "binding", "edit", "digest", "object"}
        and record["kind"] == "curve-1"
        and record["binding"] == token(binding)
        and record["edit"] == token(edit),
        "wrong inputs, proposal or protocol",
    )
    data = load(db.read(record["object"]))
    require(set(data) == _FIELDS, "wrong panel fields")
    line = Line(**{k: data[k] for k in _LINE})
    return Panel(
        line,
        data["decision"],
        data["case"],
        data["accepted"],
        binding,
        edit,
        token(record["digest"]),
    ).check()


def examine(
    layouts, *, steps=4096, margin=0.0, radius=0, required=(), protect_rows=False, max_bytes=_LIMIT
):
    """Search the same edit over aligned calibration layouts and explain vetoes.

    A tensor margin if provided must be in sorted decision-ID order.
    Each individual scan is subject to max_bytes. Python records use extra
    memory proportional to the number of intervals across all layouts.
    """
    require(
        isinstance(layouts, dict)
        and layouts
        and all(isinstance(t, Panel) for t in layouts.values()),
        "need named curve panels",
    )
    first = next(iter(layouts.values())).check()
    scans = {}
    for name, panel in layouts.items():
        require(
            panel.edit == first.edit
            and all(
                torch.equal(getattr(first, k).cpu(), getattr(panel, k).cpu())
                for k in ("decision", "case", "accepted")
            ),
            "layout labels, IDs or edit changed",
        )
        scans[name] = panel.rows(steps=steps, margin=margin, max_bytes=max_bytes)
    result = select(
        scans,
        groups=first.case.tolist(),
        radius=radius,
        required=required,
        protect_rows=protect_rows,
    )
    result.update(
        edit=first.edit,
        panels={k: t.digest for k, t in layouts.items()},
        decisions=len(first.decision),
        scans={k: t.stats for k, t in scans.items()},
    )
    return result
