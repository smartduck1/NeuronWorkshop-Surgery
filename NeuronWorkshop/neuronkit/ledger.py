"""Sparse, reversible parameter checkpoints backed by local content-addressed objects.

Create on an exclusively owned evaluation model. Reopen on a fresh copy
of the identical base. One sparse transaction may cross many layers.
Only changed coordinates and their two stored values are persisted.
Never distribute the journal as a sanitized report. Its objects contain weights.
"""

from __future__ import annotations
from collections import defaultdict
from contextlib import contextmanager, nullcontext as _no_lock
from dataclasses import dataclass
from hashlib import sha256
import copy
import torch
from torch import nn
from safetensors.torch import load
from . import cell_codec
from .object_store import Objects, require, token, canonical, parse
from .readout import fingerprint
from .systems import finite


def _bits(t):
    return t.detach().reshape(-1).contiguous().view(torch.uint8).reshape(-1, t.element_size())


def _same(a, b):
    return (
        a.dtype == b.dtype and a.shape == b.shape and torch.equal(_bits(a), _bits(b.to(a.device)))
    )


def _location(p):
    return p.device, p.untyped_storage().data_ptr()


def _flat_ids(x, limit):
    if isinstance(x, (list, tuple)):
        require(not any(isinstance(i, bool) for i in x), "boolean coordinates are invalid")
    idx = torch.as_tensor(x, device="cpu")
    require(
        idx.dtype in (torch.int32, torch.int64)
        and idx.ndim == 1
        and len(idx) > 0
        and int(idx.min()) >= 0
        and int(idx.max()) < limit,
        "index out of range or not integer",
    )
    return idx.long().contiguous().clone()


@dataclass(frozen=True)
class Cells:
    """Ordered, unique flat indices and before/after values in the parameter's actual dtype."""

    index: torch.Tensor
    before: torch.Tensor
    after: torch.Tensor

    def pack(self):
        return cell_codec.pack(self.index, self.before, self.after)

    @classmethod
    def select(cls, weight, index, values):
        idx = _flat_ids(index, weight.numel())
        require(
            isinstance(values, torch.Tensor)
            and values.shape == idx.shape
            and values.dtype == weight.dtype
            and finite(values),
            "provide finite values already rounded to the target dtype",
        )
        order = idx.argsort()
        idx = idx[order]
        require((idx[1:] > idx[:-1]).all(), "overlapping coordinates")
        a = weight.detach().view(-1)[idx.to(weight.device)].cpu()
        b = values.detach().cpu()[order].contiguous()
        require(finite(a), "nonfinite old weight")
        keep = (_bits(a) != _bits(b)).any(1)
        require(keep.any(), "empty change")
        return cls(idx[keep], a[keep], b[keep])

    @classmethod
    def unpack(cls, raw, weight, limit=512 * 1024**2):
        if cell_codec.is_packed(raw):
            idx, a, b = cell_codec.unpack(raw, weight, limit)
            require(
                finite(a) and finite(b) and (_bits(a) != _bits(b)).any(1).all(),
                "invalid or empty edit",
            )
            return cls(idx, a, b)
        contents = load(raw)
        require(set(contents) == {"index", "before", "after"}, "invalid patch object")
        idx = _flat_ids(contents["index"], weight.numel())
        a = contents["before"]
        b = contents["after"]
        require(
            a.ndim == 1
            and 0 < len(a) <= weight.numel()
            and b.shape == a.shape
            and a.dtype == b.dtype == weight.dtype
            and finite(a)
            and finite(b),
            "incompatible patch bytes",
        )
        require(len(a) * (8 + 2 * a.element_size()) <= limit, "expanded patch exceeds byte limit")
        if len(idx) == 1 and len(a) > 1:
            require(int(idx[0]) + len(a) <= weight.numel(), "patch range too long")
            idx = torch.arange(len(a)) + idx[0]
        require(
            len(idx) == len(a)
            and (idx[1:] > idx[:-1]).all()
            and (_bits(a) != _bits(b)).any(1).all(),
            "empty, overlapping or unordered patch",
        )
        return cls(idx, a, b)


def rows(weight, indices, values, axis=0):
    """Convenience for matrix row or column surgery. Returns a (flat_ids, values) pair."""
    require(
        isinstance(weight, torch.Tensor)
        and weight.ndim == 2
        and type(axis) is int
        and axis in (0, 1),
        "choose matrix axis 0 or 1",
    )
    idx = _flat_ids(indices, weight.shape[axis])
    require(
        isinstance(values, torch.Tensor) and values.shape == (len(idx), weight.shape[1 - axis]),
        "one whole vector per ID",
    )
    other = torch.arange(weight.shape[1 - axis])
    cells = (
        weight.size(1) * idx[:, None] + other
        if axis == 0
        else weight.size(1) * other + idx[:, None]
    )
    return cells.flatten(), values.flatten()


def _named(model):
    params = dict(model.named_parameters(remove_duplicate=False))
    buffers = dict(model.named_buffers(remove_duplicate=False))
    require(params and params.keys().isdisjoint(buffers), "expected materialized named parameters")
    return params, buffers


def _move(p, change, reverse):
    flat = p.view(-1)
    idx = change.index.to(device=p.device)
    src, dst = (change.after, change.before) if reverse else (change.before, change.after)
    require(_same(flat.index_select(0, idx), src), "patch does not match live bytes")
    flat.index_copy_(0, idx, dst.to(p.device))


def _digest(model, undo=None):
    """Reconstruct pristine digests, cloning at most one edited parameter at a time."""
    h = sha256()
    for tag, collection in zip(("parameter", "buffer"), _named(model)):
        for key, t in sorted(collection.items()):
            require(
                not t.is_meta and t.layout == torch.strided and not t.is_quantized,
                "unsupported model storage",
            )
            a = t.detach()
            if undo and key in undo:
                a = a.clone(memory_format=torch.contiguous_format)
                for change in reversed(undo[key]):
                    _move(a, change, True)
            h.update(canonical([tag, key, fingerprint(a)]))
            del a
    return h.hexdigest()


def _signature(model):
    require(not any(m.training for m in model.modules()), "eval mode required")
    return tuple(
        (
            tag,
            k,
            id(v),
            _location(v),
            v._version if not v.is_inference() else fingerprint(v),
            v.dtype,
            tuple(v.shape),
            tuple(v.stride()),
            v.storage_offset(),
        )
        for tag, mapping in enumerate(_named(model))
        for k, v in mapping.items()
    )


def _bound(model, key):
    from .graft import _overlap

    p = model.get_parameter(key)
    require(
        p.is_contiguous()
        and not p.is_inference()
        and p.is_floating_point()
        and p.numel() > 0
        and not p.is_meta,
        "edit requires a materialized floating contiguous parameter with a version counter",
    )
    matching = [
        n for table in _named(model) for n, t in table.items() if t.numel() and _overlap(p, t)
    ]
    require(matching == [key], "shared parameter or buffer storage cannot be edited")
    return p


class Ledger:
    """Commit, trial, reopen and trace sparse changes on a single-writer model.

    Normal use is Ledger.create(model, path, identity=...), Ledger.open on a
    newly loaded base, ledger.trial(changes) for a temporary branch, then
    commit(changes, label, chain=...) after independent checks. Checksums
    cover every parameter and buffer. Pass an identity describing all additional
    state, including the model configuration, tokenizer and evaluation recipe.
    """

    def __init__(self, model, directory, identity, limit, create):
        require(
            isinstance(model, nn.Module) and isinstance(identity, str) and identity.strip(),
            "provide an evaluation model and explicit experiment identity",
        )
        self.model = model
        self._using = False
        self._dirty = False
        self._version = _signature(model)
        root = dict(
            kind="origin-v1",
            identity=identity,
            source=_digest(model),
            architecture=[type(model).__module__, type(model).__qualname__],
        )
        self.root_id = sha256(canonical(root)).hexdigest()
        self.source = root["source"]
        self.store = Objects(directory, limit=limit, create=create)
        self.head_id = self.root_id
        with self.store.exclusive(), torch.no_grad():
            if create:
                self.store.publish(self.store.save(root), None)
            else:
                end = self.store.head()
                history = self._path(end)
                require(
                    self.store.record(self.root_id) == root,
                    "base model, settings or architecture differ",
                )
                actions = [(change, False) for _, node in history for change in self._read(node)]
                self._stage(actions)
                self.head_id = end
                self._version = _signature(model)

    @classmethod
    def create(cls, model, directory, *, identity, limit=512 * 1024**2):
        return cls(model, directory, identity, limit, True)

    @classmethod
    def open(cls, model, directory, *, identity, limit=512 * 1024**2):
        return cls(model, directory, identity, limit, False)

    @contextmanager
    def _use(self, *, publish=False):
        require(
            not self._dirty, "session invalid after observer mutation, reopen the original base"
        )
        require(not self._using, "overlapping use of this ledger")
        self._using = True
        try:
            with self.store.exclusive() if publish else _no_lock():
                require(
                    self.store.head() == self.head_id, "stale writer, reopen on the original base"
                )
                require(
                    _signature(self.model) == self._version,
                    "live model replaced or modified outside the ledger",
                )
                yield
        finally:
            self._using = False

    def _path(self, end):
        seen = set()
        branch = []
        while end != self.root_id:
            require(end not in seen, "cyclic history")
            seen.add(end)
            node = self.store.record(end)
            require(
                node.get("kind") == "change-v1"
                and node.get("root") == self.root_id
                and isinstance(node.get("parts"), dict)
                and bool(node["parts"]),
                "unrelated base, experiment or invalid revision",
            )
            require(
                type(node.get("label")) is str
                and node["label"].strip()
                and type(node.get("evidence")) is dict
                and node.get("policy") in ("graded", "unchecked"),
                "incomplete checkpoint metadata",
            )
            if node["policy"] == "graded":
                require(node["evidence"].get("accepted") is True, "unaccepted edit")
            branch.append((end, node))
            end = token(node["parent"])
        self.store.read(self.root_id)
        return branch[::-1]

    def _read(self, record):
        return [
            (key, Cells.unpack(self.store.read(blob), _bound(self.model, key), self.store.limit))
            for key, blob in sorted(record["parts"].items())
        ]

    def _prepare(self, proposed):
        require(
            isinstance(proposed, dict) and proposed,
            "supply a nonempty map of parameter names to (indices, values)",
        )
        result = []
        for key, entry in sorted(proposed.items()):
            require(
                type(key) is str and key and isinstance(entry, (tuple, list)) and len(entry) == 2,
                "malformed sparse change",
            )
            change = Cells.select(_bound(self.model, key), *entry)
            require(
                len(change.index) * (8 + 2 * change.before.element_size()) <= self.store.limit,
                "expanded patch exceeds byte limit",
            )
            result.append((key, change))
        return result

    @torch.no_grad()
    def _verify(self, end, extra=()):
        undo = defaultdict(list)
        for _, record in self._path(end):
            for name, delta in self._read(record):
                undo[name].append(delta)
        for name, delta in extra:
            undo[name].append(delta)
        require(_digest(self.model, undo) == self.source, "unrecorded parameter or buffer change")
        return True

    def verify(self):
        """Check all ancestors, all touched byte ranges and the untouched base."""
        with self._use():
            return self._verify(self.head_id)

    @torch.no_grad()
    def _restore(self, done):
        self._dirty = True
        for key, p, delta, reverse in reversed(done):
            value = delta.after if reverse else delta.before
            p.view(-1).index_copy_(0, delta.index.to(p.device), value.to(p.device))
        self._version = _signature(self.model)
        self._dirty = False

    def _recover(self, done):
        """An observer may have modified a cell outside the staging area."""
        self._restore(done)
        self._dirty = True
        self._verify(self.head_id)
        self._dirty = False

    def guarded(self, chain):
        """Make the grade-and-commit workflow the default for this experiment."""
        return GuardedSession(self, chain)

    @torch.no_grad()
    def _stage(self, actions):
        done = []
        try:
            for (key, change), reverse in actions:
                p = _bound(self.model, key)
                _move(p, change, reverse)
                done.append((key, p, change, reverse))
        except BaseException:
            self._restore(done)
            raise
        return done

    @contextmanager
    def trial(self, changes, *, audit=True):
        """Never write HEAD. Restore all listed cells even if evaluation raises.

        audit=False is for local exploration. It checks version counters and
        touched bytes only. Tensor.data, NumPy views and foreign writers can
        bypass counters. Every durable revision still uses a complete audit.
        """
        require(type(audit) is bool, "invalid audit option")
        with self._use(), torch.no_grad():
            if audit:
                self._verify(self.head_id)
            prepared = self._prepare(changes)
            done = self._stage([(part, False) for part in prepared])
            try:
                active = _signature(self.model)
                yield self.model
                require(_signature(self.model) == active, "trial observer modified model")
                if audit:
                    self._verify(self.head_id, prepared)
            except BaseException:
                self._recover(done)
                raise
            else:
                self._restore(done)

    def _publish(self, end, done):
        parent = self.head_id
        try:
            self.store.publish(end, parent)
            self.head_id = end
        except BaseException:
            # If the replace already completed, HEAD is the authority.
            if self.store.head() == end:
                self.head_id = end
            else:
                self._restore(done)
            raise
        finally:
            self._version = _signature(self.model)

    @torch.no_grad()
    def commit(self, changes, label, *, chain=None, unchecked=False, notes=None):
        """Grade with LiveChain or explicitly declare an ungraded experiment.

        A rejected candidate gets no durable weight revision. Use LiveChain
        with its own evidence directory if you want to retain rejected trials.
        """
        require(
            type(label) is str
            and label.strip()
            and type(unchecked) is bool
            and ((chain is None) == unchecked),
            "provide a LiveChain or explicitly choose unchecked=True",
        )
        details = {} if notes is None else parse(canonical(notes))
        with self._use(publish=True):
            self._verify(self.head_id)
            staged = self._prepare(changes)
            parent = self.head_id
            identity = dict(
                parent=parent, patches={k: sha256(d.pack()).hexdigest() for k, d in staged}
            )
            if chain is not None:
                try:
                    baseline = chain.baseline(self.model)
                    require(
                        self._version == _signature(self.model), "baseline observer modified model"
                    )
                    self._verify(parent)
                except BaseException:
                    self._recover([])
                    raise
            done = self._stage([(part, False) for part in staged])
            try:
                live = _signature(self.model)
                verdict = {}
                if chain is not None:
                    verdict = chain.assess(
                        self.model, baseline, label, identity=copy.deepcopy(identity)
                    )
                    require(
                        isinstance(verdict, dict) and verdict.get("accepted") is True,
                        "live evidence rejected edit",
                    )
                require(live == _signature(self.model), "observer modified candidate")
                self._verify(parent, staged)
                parts = {name: self.store.write(cells.pack()) for name, cells in staged}
                require(parts == identity["patches"], "payload identity changed")
                node = dict(
                    kind="change-v1",
                    root=self.root_id,
                    parent=parent,
                    label=label,
                    parts=parts,
                    policy="unchecked" if unchecked else "graded",
                    evidence=verdict,
                    notes=details,
                )
                revision = self.store.save(node)
            except BaseException:
                self._recover(done)
                raise
            self._publish(revision, done)
            return revision

    def history(self, revision=None):
        """Public metadata for one line of descent, ordered parent first."""
        branch = self._path(self.head_id if revision is None else revision)
        return [dict(revision=key, **row) for key, row in branch]

    def branches(self):
        """Find all valid saved branch tips, even after reopening a different branch."""
        nodes = {self.root_id}
        parents = set()
        for p in (self.store.root / "objects").iterdir():
            if len(p.name) != 64 or not p.is_file() or p.is_symlink():
                continue
            with p.open("rb") as f:
                if f.read(1) != b"{":
                    continue
            obj = self.store.record(p.name)
            if obj.get("kind") == "change-v1" and obj.get("root") == self.root_id:
                nodes.add(p.name)
                parents.add(token(obj["parent"]))
        require(parents <= nodes, "missing parent record")
        tips = nodes - parents
        for t in tips:
            self._path(t)
        return sorted(tips)

    def trace(self, name, index, *, revision=None):
        """Find exactly when a particular parameter element changed, including reversals."""
        p = _bound(self.model, name)
        target = _flat_ids([index], p.numel())[0]
        trail = []
        for key, record in self._path(self.head_id if revision is None else revision):
            if name not in record["parts"]:
                continue
            d = Cells.unpack(self.store.read(record["parts"][name]), p, self.store.limit)
            j = int(torch.searchsorted(d.index, target))
            if j == len(d.index) or d.index[j] != target:
                continue
            trail.append(
                dict(
                    revision=key,
                    label=record["label"],
                    before=float(d.before[j]),
                    after=float(d.after[j]),
                    policy=record["policy"],
                )
            )
        return trail

    def index(self, *, revision=None, names=None, max_events=1_000_000, audit=True):
        """Create an immutable per-cell history for fast repeated queries on one branch."""
        from .history_index import HistoryIndex

        return HistoryIndex.build(
            self, revision=revision, names=names, max_events=max_events, audit=audit
        )

    def _route(self, old, end):
        left = self._path(old)
        right = self._path(end)
        i = 0
        while i < min(len(left), len(right)) and left[i][0] == right[i][0]:
            i += 1
        back = [(p, True) for _, node in reversed(left[i:]) for p in reversed(self._read(node))]
        forward = [(p, False) for _, node in right[i:] for p in self._read(node)]
        return back + forward

    @torch.no_grad()
    def checkout(self, revision):
        """Move between branches by reversing to the shared ancestor, then replaying forward."""
        with self._use(publish=True):
            self._verify(self.head_id)
            if revision == self.head_id:
                return revision
            path = self._route(self.head_id, token(revision))
            done = self._stage(path)
            try:
                self._verify(revision)
            except BaseException:
                self._restore(done)
                raise
            self._publish(revision, done)
            return revision

    def rollback(self, steps=1):
        require(type(steps) is int and steps >= 0, "nonnegative step count required")
        ids = [self.root_id] + [key for key, _ in self._path(self.head_id)]
        require(steps < len(ids), "rollback precedes the base")
        return self.checkout(ids[-1 - steps])

    @contextmanager
    def view(self, revision):
        """Evaluate a historical model temporarily. HEAD stays unchanged, including on exceptions."""
        with self._use(), torch.no_grad():
            self._verify(self.head_id)
            done = self._stage(self._route(self.head_id, revision))
            try:
                self._verify(revision)
                active = _signature(self.model)
                yield self.model
                require(_signature(self.model) == active, "historical observer modified model")
                self._verify(revision)
            except BaseException:
                self._recover(done)
                raise
            else:
                self._restore(done)

    def walk(self, measure, *, revision=None, strict=True):
        """Evaluate each ancestor in order with one pass over the patches.

        measure(model) must be read-only and return detached ordinary data.
        Strict re-hashes each step. The optional fast path trusts versioned
        updates within the walk and still hashes the base and final result.
        HEAD never changes. Each observer must hold the model exclusively.
        """
        require(callable(measure) and type(strict) is bool, "invalid history observer")
        target = self.head_id if revision is None else token(revision)
        with self._use(publish=True), torch.no_grad():
            self._verify(self.head_id)
            series = [(self.root_id, None)] + self._path(target)
            done = self._stage(self._route(self.head_id, self.root_id))
            previous = None
            results = []
            try:
                for key, node in series:
                    if node is not None:
                        parts = self._read(node)
                        done.extend(self._stage([(p, False) for p in parts]))
                    marker = _signature(self.model)
                    record = copy.deepcopy(measure(self.model))
                    require(marker == _signature(self.model), "history observer modified model")
                    if strict or key == target:
                        self._verify(key)
                    results.append(
                        dict(
                            name=key,
                            parent=previous,
                            label="origin" if node is None else node["label"],
                            observation=record,
                        )
                    )
                    previous = key
                require(self.store.head() == self.head_id, "ledger head moved")
            finally:
                self._recover(done)
            return results


class GuardedSession:
    """Use the same grader for experiments, durable checkpoints and later diagnosis."""

    def __init__(self, ledger, chain):
        require(
            callable(getattr(chain, "baseline", None)) and callable(getattr(chain, "assess", None)),
            "provide a live evidence chain",
        )
        self.ledger = ledger
        self.chain = chain

    @torch.no_grad()
    def preview(self, changes, label, *, audit=True):
        """Record a verdict and always restore. Preview never authorizes a future commit."""
        db = self.ledger
        require(type(label) is str and label.strip(), "label required")
        with db._use():
            if audit:
                db._verify(db.head_id)
            try:
                parent = self.chain.baseline(db.model)
                require(db._version == _signature(db.model), "observer modified baseline")
                if audit:
                    db._verify(db.head_id)
            except BaseException:
                db._recover([])
                raise
            prior = db.head_id
            staged = db._prepare(changes)
            # Freeze index lists and source values before calling any more observers.
            patch = {k: (d.index, d.after) for k, d in staged}
            identity = dict(
                parent=prior,
                preview=True,
                patches={k: sha256(d.pack()).hexdigest() for k, d in staged},
            )
        with db.trial(patch, audit=audit) as m:
            require(db.head_id == prior, "head moved during preview")
            return copy.deepcopy(self.chain.assess(m, parent, label, identity=identity))

    def commit(self, changes, label, *, notes=None):
        return self.ledger.commit(changes, label, chain=self.chain, notes=notes)

    def sweep(self, candidates, **options):
        """Compare several alternatives from the same parent. See neuronkit.trials."""
        from .trials import sweep

        return sweep(self, candidates, **options)

    def confirm(self, receipt, changes, *, notes=None):
        """Require a matching preview and then grade again from scratch."""
        from .trials import confirm

        return confirm(self, receipt, changes, notes=notes)

    def timeline(self, *, revision=None, strict=True):
        """Find losses, restorations and first token forks per repeated run on this path."""
        if "." in (__package__ or ""):
            from ..wsp_tools.wsp_live_surgery import trace
        else:
            from wsp_tools.wsp_live_surgery import trace

        def observe(model):
            parent = self.chain.baseline(model)
            if isinstance(parent, dict):
                return {
                    f"{i + 1}/{k}": rows
                    for k, panels in parent.items()
                    for i, rows in enumerate(panels)
                }
            out = {"1/default": parent}
            if getattr(self.chain, "repeat_check", False):
                out["2/default"] = self.chain.repetitions[-1]["rows"]
            return out

        records = self.ledger.walk(observe, revision=revision, strict=strict)
        names = records[0]["observation"].keys()
        require(all(row["observation"].keys() == names for row in records), "missing run")
        result = {}
        for key in names:
            series = [
                dict(name=r["name"], parent=r["parent"], rows=r["observation"][key])
                for r in records
            ]
            result[key] = trace(series)
        return dict(labels={r["name"]: r["label"] for r in records}, runs=result)
