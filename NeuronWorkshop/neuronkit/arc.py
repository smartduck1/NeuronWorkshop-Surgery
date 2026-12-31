"""Connect a normalized neuron edit, full vocabulary sweep and durable review.

The model owner supplies named, aligned hidden paths and their identities.
Only calibration data belong here. No mutation, prompt dispatch, live
answer checking or substitution happens inside the model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path

import torch
from safetensors.torch import save, load

from .curve_store import capture, examine, store, restore
from .object_store import Objects, require, token, canonical
from .vocabulary import shortlist

_LIMIT = 512 * 1024**2


@dataclass(frozen=True)
class Review:
    panels: dict
    ids: torch.Tensor
    lengths: torch.Tensor
    report: dict
    _seal: str = field(init=False, repr=False)

    def _summary(self):
        return sha256(
            canonical(
                dict(report=self.report, panels={k: p.digest for k, p in self.panels.items()})
            )
        ).hexdigest()

    def __post_init__(self):
        object.__setattr__(self, "_seal", self._summary())

    def _check(self):
        require(self._seal == self._summary(), "review metadata changed")
        n = self.ids.size(0)
        require(
            self.ids.ndim == 2
            and self.ids.dtype == torch.long
            and self.ids.min() >= 0
            and self.lengths.shape == (n,)
            and self.lengths.dtype == torch.long
            and self.lengths.device == self.ids.device
            and self.lengths.min() >= 2
            and self.lengths.max() <= self.ids.size(1),
            "invalid token table",
        )
        x = self.ids
        mask = torch.arange(1, x.size(1), device=x.device) < self.lengths[:, None]
        require(
            torch.where(mask, x[:, 1:] > x[:, :-1], x[:, 1:] == x[:, :-1]).all(),
            "token order or padding changed",
        )
        for p in self.panels.values():
            require(
                p.accepted.shape == x.shape and p.accepted.device == x.device, "wrong token panel"
            )
        from .readout import fingerprint

        require(fingerprint(x, self.lengths) == self.report["map"], "changed vocabulary")
        return self

    def search(self, **options):
        """Replay the search without the model. Report drift from observed logits."""
        self._check()
        result = examine(self.panels, **options)
        from copy import deepcopy

        result["vocabulary"] = deepcopy(self.report)
        if sum(self.report["baseline_mismatches"].values()):
            result.update(status="calibration mismatch", selection=None)
        return result

    def predict(self, strength):
        """Named original token IDs in ascending decision order."""
        self._check()
        y = {}
        for tag, p in self.panels.items():
            local = p.check().line.relative(strength).argmax(1, keepdim=True)
            y[tag] = self.ids.gather(1, local)[:, 0]
        return y

    def save(self, directory, *, max_bytes=_LIMIT):
        """Create one trusted receipt for a group of private local caches."""
        self._check()
        require(type(max_bytes) is int and max_bytes >= 256, "invalid limit")
        db = Objects(directory, create=True, limit=max_bytes)
        with db.exclusive():
            require((self.ids.numel() + len(self.lengths)) * 8 <= max_bytes, "token map too large")
            data = save(
                dict(
                    ids=self.ids.detach().cpu().contiguous(),
                    lengths=self.lengths.detach().cpu().contiguous(),
                )
            )
            parts = []
            for i, (name, p) in enumerate(self.panels.items()):
                key = store(p, db.root / str(i), max_bytes=max_bytes)
                parts.append(dict(key=key, name=name, binding=p.binding, edit=p.edit))
            key = db.save(
                dict(kind="arc-1", report=self.report, tokens=db.write(data), parts=parts)
            )
            db.publish(key, None)
            require(db.head() == key, "group commit failed")
        return key


def reopen(directory, *, receipt, bindings=None, edit=None, max_bytes=_LIMIT):
    """Use a previously trusted group receipt. Optionally require expected bindings.

    The byte limit is per object. Only open archives from trusted sources.
    Every tensor is restored on the CPU.
    """
    db = Objects(Path(directory), limit=max_bytes)
    require(db.head() == token(receipt), "review pointer changed")
    m = db.record(receipt)
    require(
        m.get("kind") == "arc-1"
        and type(m.get("parts")) is list
        and m["parts"]
        and type(m.get("report")) is dict,
        "bad review index",
    )
    refs = m["parts"]
    names = [p["name"] for p in refs]
    require(
        len(set(names)) == len(names)
        and all(type(k) is str and k.strip() for k in names)
        and len({item["edit"] for item in refs}) == 1,
        "invalid layout set",
    )
    if bindings is not None:
        require(
            bindings == {item["name"]: item["binding"] for item in refs},
            "different layout bindings",
        )
    if edit is not None:
        require(token(edit) == refs[0]["edit"], "different weight edit")
    data = load(db.read(m["tokens"]))
    require(set(data) == {"ids", "lengths"}, "bad token table")
    panels = {
        p["name"]: restore(
            db.root / str(i),
            receipt=p["key"],
            binding=p["binding"],
            edit=p["edit"],
            max_bytes=max_bytes,
        )
        for i, p in enumerate(refs)
    }
    return Review(panels, data["ids"], data["lengths"], m["report"])._check()


@torch.no_grad()
def prepare(
    weight, layouts, answers, *, decision, case, bindings, edit, max_bytes=_LIMIT, **options
):
    """Construct a Review from a frozen output weight and named hidden Lines.

    Use vocabulary.trajectory to build each hidden Line. The caller supplies
    decision IDs and group IDs in the common input order. Returns predictions
    in sorted decision order. Each layout binding is a digest of its actual
    input and settings. Include the complete source model and edit definition
    in edit. Options include gain, observed, reserve, block and limit.
    """
    from .readout import fingerprint

    token(edit)
    require(
        isinstance(layouts, dict) and isinstance(bindings, dict) and set(bindings) == set(layouts),
        "one input binding per layout",
    )
    for key in bindings.values():
        token(key)
    short = shortlist(weight, layouts, answers, max_bytes=max_bytes, **options)
    panels = {
        k: capture(
            line,
            short.accepted,
            decision=decision,
            case=case,
            binding=bindings[k],
            edit=edit,
            max_bytes=max_bytes,
        )
        for k, line in short.lines.items()
    }
    arr = decision.argsort()
    ids = short.ids[arr]
    lengths = short.counts[arr]
    report = dict(short.report, map=fingerprint(ids, lengths))
    return Review(panels, ids, lengths, report)._check()
