"""Attach factored response evidence and replayable proposals to a Ledger.

Archives contain sensitive activations, gradients and weight metadata.
Keep them private. Bind the context token to the complete input order,
rivals, measurement code, host options and numeric runtime. The ledger
already covers model bytes and its current parent. Archive objects do
not move HEAD. A proposed change still needs a real guarded trial.
"""

from __future__ import annotations
from dataclasses import dataclass, asdict
from hashlib import sha256
import torch
from safetensors.torch import save, load
from .object_store import require, token, canonical
from .ledger import Ledger, _bound
from .tailgrad import Factors
from .grad_scaling import Audit
from .systems import finite
from .needle import Finder, Choice
from .readout import fingerprint


def identity(settings, *inputs):
    """Build a context digest from JSON settings and ordered input tensors."""
    require(
        type(settings) is dict
        and settings
        and inputs
        and all(
            isinstance(z, torch.Tensor) and not z.is_meta and z.layout == torch.strided
            for z in inputs
        ),
        "missing ordered inputs",
    )
    return sha256(canonical(dict(settings=settings, inputs=fingerprint(*inputs)))).hexdigest()


def _same(a, b):
    return bool(
        a.dtype == b.dtype
        and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
    )


def _archive(tensor):
    x = tensor.detach().cpu().contiguous()
    # Downcast only when a round trip preserves every source bit.
    if x.dtype in (torch.float32, torch.float64):
        h = x.half()
        if _same(x, h.to(x)):
            x = h
    return x


def _payload(v, keys):
    return {key: getattr(v, key).detach().cpu().contiguous() for key in keys}


def _require_vectors(vals, n, d, c):
    shape = {"source": (n, c), "out": (n, d), "scores": (n,), "slack": (n,)}
    for k, s in shape.items():
        x = vals[k]
        require(
            isinstance(x, torch.Tensor)
            and x.dtype in (torch.float16, torch.float32, torch.float64)
            and x.shape == s
            and finite(x),
            "invalid archived factor",
        )
    require(bool((vals["slack"] >= 0.0).all()), "negative retention allowance")


def _payload_check(audit, n):
    names = ("scale", "witness", "relative", "absolute", "overflow", "silent")
    require(
        isinstance(audit, Audit)
        and type(audit.backward_calls) is int
        and audit.backward_calls >= 2,
        "invalid numerical audit",
    )
    values = _payload(audit, names)
    for k, v in values.items():
        require(v.shape == (n, 1), "misaligned numerical audit")
        if k not in ("overflow", "silent"):
            require(
                v.is_floating_point() and finite(v) and bool((v >= 0.0).all()),
                "invalid audit measurement",
            )
    require(
        values["overflow"].dtype == torch.long
        and bool((values["overflow"] >= 0).all())
        and values["silent"].dtype == torch.bool
        and bool((values["witness"] > 0.0).all())
        and bool((values["scale"] > values["witness"]).all()),
        "invalid scale evidence",
    )
    return values


def remember(ledger, name, factors, slack, *, parent, context, audit=None, max_bytes=512 * 1024**2):
    """Persist one derivative per case for one linear call on a single step.

    Supply the revision at which you actually ran the model. No silent
    reshaping of temporal or multiple-objective factors. To use another
    objective, save it under a separate context with a matching audit.
    """
    require(
        isinstance(ledger, Ledger)
        and ledger.head_id == token(parent)
        and type(name) is str
        and isinstance(factors, Factors)
        and type(max_bytes) is int,
        "wrong ledger parent, parameter, factor type or budget",
    )
    token(context)
    n, k, t, d, c = factors.shape()
    require(
        t == k == 1 and isinstance(slack, torch.Tensor) and slack.shape == (n,),
        "archive requires one step and one score per case",
    )
    total = sum(
        q.numel() * q.element_size()
        for q in (factors.entry, factors.upstream, factors.scores, slack)
    )
    require(max_bytes >= 3 * total + 128 * n + 16384, "factor archive exceeds budget")
    values = dict(
        source=factors.entry[:, 0],
        out=factors.upstream[:, 0, 0],
        scores=factors.scores[:, 0],
        slack=slack,
    )
    _require_vectors(values, n, d, c)
    if audit is not None:
        values.update(_payload_check(audit, n))
        require(
            torch.equal(values["silent"][:, 0], (values["out"] == 0.0).all(1).cpu()),
            "wrong silent rows",
        )
    with ledger._use(publish=True):
        ledger._verify(parent)
        p = _bound(ledger.model, name)
        require(
            p.shape == (d, c) and p.dtype in (torch.float16, torch.float32, torch.float64),
            "parameter and factors disagree",
        )
        store = ledger.store
        ids = {}
        for label, x in values.items():
            z = _archive(x) if label in ("source", "out") else x.detach().contiguous().cpu()
            ids[label] = store.write(save({"tensor": z}))
        return store.save(
            dict(
                kind="response-v1",
                parent=parent,
                context=context,
                parameter=name,
                matrix=fingerprint(p),
                rows=n,
                objects=ids,
                bytes=sum(store.file(h).stat().st_size for h in set(ids.values())),
                calls=None if audit is None else audit.backward_calls,
            )
        )


def _validate(ledger, record, context):
    require(
        record["kind"] == "response-v1"
        and record["parent"] == ledger.head_id
        and record["context"] == token(context),
        "measurement parent or context differs",
    )
    p = _bound(ledger.model, record["parameter"])
    require(p.ndim == 2 and record["matrix"] == fingerprint(p), "captured matrix has changed")
    return p


@dataclass(frozen=True)
class Book:
    key: str
    context: str
    parameter: str
    parent: str
    bytes: int
    finder: Finder
    margins: torch.Tensor
    audit: Audit | None

    def reconstruct(self, i, *, max_bytes=512 * 1024**2):
        """Restore one local PyTorch weight gradient on CPU in factor dtype.

        Use the native contraction order, including signed zeros. The exact
        bits may still depend on kernel, arithmetic and device. For a
        higher-precision mathematical derivative, pass through float64.
        """
        a, b = self.finder._a, self.finder._b
        require(
            type(i) is int
            and 0 <= i < len(a)
            and type(max_bytes) is int
            and max_bytes >= 16 * a.shape[1] * b.shape[1] + 32 * (a.shape[1] + b.shape[1]),
            "bad derivative row or workspace budget",
        )
        x = torch.from_numpy(b[i : i + 1].copy())
        z = torch.from_numpy(a[i : i + 1].copy())
        typ = torch.promote_types(x.dtype, z.dtype)
        y = x.to(typ).T.mm(z.to(typ)).T
        require(finite(y), "gradient does not fit stored precision")
        return y

    def propose(self, ledger, targets, *, radius, k=1, importance=None, engine=None):
        """Save the complete ranking and its certified query as an object.

        The reference implementation or a compatible compiled Index can
        produce the ranking. A truncated search never creates a proposal.
        """
        from .needle_index import Index

        if engine is None:
            engine = self.finder
        require(
            engine is self.finder or (type(engine) is Index and engine.finder is self.finder),
            "index from a different measurement",
        )
        result = engine.rank(targets, radius=radius, k=k, importance=importance)
        require(result.certified and result.choices, "no complete positive ranking")
        priorities = list(importance) if importance is not None else [1.0] * len(targets)
        query = dict(targets=list(targets), radius=radius, k=k, importance=priorities)
        for item in result.choices:
            _checked(self.finder, item, query)
        with ledger._use(publish=True):
            ledger._verify(self.parent)
            _validate(ledger, ledger.store.record(self.key), self.context)
            return ledger.store.save(
                dict(
                    kind="ranking-v1",
                    book=self.key,
                    query=query,
                    choices=[asdict(s) for s in result.choices],
                )
            )


def reopen(ledger, key, *, context, max_bytes=1024 * 1024**2):
    """Verify every saved object, the ledger parent and the live model."""
    require(
        isinstance(ledger, Ledger) and type(max_bytes) is int and max_bytes > 0,
        "invalid ledger or budget",
    )
    with ledger._use():
        store = ledger.store
        ledger._verify(ledger.head_id)
        record = store.record(key)
        p = _validate(ledger, record, context)
        n = record["rows"]
        require(type(n) is int and n > 0 and type(record["objects"]) is dict, "bad archive")
        fields = {"source", "out", "slack", "scores"}
        if record["calls"] is not None:
            fields.update(("scale", "witness", "relative", "absolute", "silent", "overflow"))
        require(set(record["objects"]) == fields, "archive fields differ")
        size = 0
        for item in record["objects"].values():
            size += store.file(item).stat().st_size
        require(
            4 * size + 3 * p.numel() * p.element_size() <= max_bytes, "archive too large to reopen"
        )
        values = {k: load(store.read(obj))["tensor"] for k, obj in record["objects"].items()}
        _require_vectors(values, n, *p.shape)
        audit = None
        if record["calls"] is not None:
            audit = Audit(
                **{
                    k: v for k, v in values.items() if k not in ("source", "out", "slack", "scores")
                },
                backward_calls=record["calls"],
            )
            _payload_check(audit, n)
            require(
                torch.equal(audit.silent[:, 0], (values["out"] == 0.0).all(1)), "wrong silent rows"
            )
        bank = Finder(
            p.detach().cpu(), values["out"], values["source"], values["slack"], max_bytes=max_bytes
        )
        return Book(
            key,
            context,
            record["parameter"],
            record["parent"],
            record["bytes"],
            bank,
            values["scores"],
            audit,
        )


def _checked(bank, item, query):
    t = query["targets"]
    step = item.value - item.old
    require(0.0 < abs(step) <= query["radius"], "candidate exceeds query radius")
    scores = bank.score(item)
    require(bool((scores >= -torch.from_numpy(bank._g.copy())).all()), "guard violation")
    a = bank._a[t, item.row].astype("d") * query["importance"]
    g = a * bank._b[t, item.column].astype("d") * step
    require(
        item.gain > 0.0 and float(g.min()) == item.gain and t[int(g.argmin())] == item.limiter,
        "candidate gain or limiting row differs",
    )


def patch(ledger, key, *, context, rank=0, max_bytes=1024 * 1024**2):
    """Return (sparse changes, notes) to pass to Ledger.trial or guarded.commit.

    A digest is a local corruption check. It does not authenticate the
    evidence or promise a full-network improvement. Never ingest weights or
    activations from untrusted archives. Validate the final reply separately.
    """
    require(
        isinstance(ledger, Ledger) and type(rank) is int and rank >= 0, "invalid ledger or index"
    )
    data = ledger.store.record(key)
    require(data["kind"] == "ranking-v1" and rank < len(data["choices"]), "missing proposal")
    book = reopen(ledger, data["book"], context=context, max_bytes=max_bytes)
    item = Choice(**data["choices"][rank])
    _checked(book.finder, item, data["query"])
    row, col = item.row, item.column
    p = _bound(ledger.model, book.parameter)
    cells = {book.parameter: ([row * p.size(1) + col], torch.tensor([item.value], dtype=p.dtype))}
    return cells, dict(
        proposal=key, evidence=book.key, rank=rank, context=context, predicted_minimum=item.gain
    )
