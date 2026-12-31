"""Resumable, content-addressed trials. Only publish after outer cleanup.

A run can share an expensive prefix across many dependent tests. Bind
every setting, input, device layout, seed, model and implementation that
can alter behavior. Stored reports can contain private material. Use a
trusted local directory. Integrity digests are not signatures.
"""

from __future__ import annotations
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from .object_store import Objects, require, token, canonical, parse
from .readout import fingerprint


def file_id(path):
    """Stream a file without materializing a checkpoint in RAM."""
    h = sha256()
    with Path(path).open("rb") as stream:
        while raw := stream.read(1024**2):
            h.update(raw)
    return h.hexdigest()


def _valid(d):
    require(
        isinstance(d, dict) and all(type(k) is str and k and len(k) <= 256 for k in d),
        "expected named fields",
    )
    return d


def _json(x):
    result = parse(canonical(_valid(x)))
    require(result == x, "use plain finite JSON objects, not tuples or non-string keys")
    return result


@contextmanager
def restored(model, keys=None, *, buffers=True):
    """Check original registration, storage and bytes across a full trial.

    Put this outside every context which makes a temporary edit. A raised
    exception rejects the result. This check does not itself undo changes.
    When keys is supplied, only those parameter or buffer names are checked.
    The local execution graph and hook ordering are checked in either case.
    """
    from torch import nn
    from .graph_watch import capture

    require(
        isinstance(model, nn.Module) and type(buffers) is bool, "need a module and buffer policy"
    )
    if keys is not None:
        require(
            isinstance(keys, (tuple, list))
            and keys
            and all(type(k) is str and k for k in keys)
            and len(keys) == len(set(keys)),
            "invalid monitored names",
        )
        keys = tuple(keys)

    def values():
        items = dict(model.named_parameters(remove_duplicate=False))
        if buffers:
            items.update(model.named_buffers(remove_duplicate=False))
        require(
            bool(items) and (keys is None or set(keys) <= set(items)), "missing parameter or buffer"
        )
        return items if keys is None else {k: items[k] for k in keys}

    def stamp(x):
        require(not x.is_meta, "cannot attest a meta parameter")
        return (
            str(x.device),
            x.data_ptr(),
            tuple(x.stride()),
            bool(x.requires_grad),
            fingerprint(x),
        )

    old = values()
    before = {k: stamp(v) for k, v in old.items()}
    graph = capture(model)
    try:
        yield
    finally:
        new = values()
        issues = set(old) ^ set(new)
        for k in old.keys() & new.keys():
            if new[k] is not old[k] or stamp(new[k]) != before[k]:
                issues.add(k)
        graph.require_same(model)
        require(not issues, "unrestored model state at " + ", ".join(sorted(issues)[:12]))


@dataclass(frozen=True)
class Result:
    revision: str
    task: str
    metrics: dict
    files: dict
    cached: bool


class Campaign:
    """Append one successful step at a time under a short local branch name.

    execute takes a synchronous callback and calls it without arguments
    while the journal writer is locked. Return a dictionary of notes or
    (notes, {label: bytes}). A returned result is the immutable revision
    identity for future parents. Only commit after every context including
    cleanup exited successfully. Side effects outside this journal belong
    to the callback. Never call execute recursively on the same journal.
    """

    def __init__(self, directory, configuration, *, create=False, limit=512 * 1024**2):
        self._config = canonical(_json(configuration))
        require(bool(configuration), "provide reproducible settings")
        self._stamp = sha256(self._config).hexdigest()
        self.db = Objects(directory, limit=limit, create=create)
        self._seen = {}
        self._requests = {}
        self._last = None
        self._busy = False
        if create:
            with self.db.exclusive():
                start = self.db.save(dict(format="campaign1", configuration=parse(self._config)))
                self.db.publish(start, None)
        self.refresh()

    def refresh(self):
        """Verify new history since the last successful refresh."""
        current = self.db.head()
        tip = current
        new = []
        visited = set()
        while current != self._last:
            require(current not in visited and current not in self._seen, "history rewritten")
            visited.add(current)
            d = self.db.record(current)
            if d.get("format") == "campaign1":
                require(
                    self._last is None
                    and d == dict(format="campaign1", configuration=parse(self._config)),
                    "different run configuration or rewound journal",
                )
                break
            require(
                set(d) == {"format", "request", "previous", "metrics", "files"}
                and d["format"] == "trial1",
                "unexpected trial schema",
            )
            task = _valid(d["request"])
            require(
                set(task) == {"stage", "parents", "input", "run"}
                and task["run"] == self._stamp
                and type(task["stage"]) is str
                and task["stage"],
                "unbound stage",
            )
            for part in ("input", "parents"):
                _valid(task[part])
            _valid(d["metrics"])
            for h in _valid(d["files"]).values():
                token(h)
            new.append((current, task))
            current = token(d["previous"])
        additions = {}
        stages = {}
        for key, task in reversed(new):
            require(
                all(token(p) in self._seen or p in additions for p in task["parents"].values()),
                "missing stage dependency",
            )
            label = sha256(canonical(task)).hexdigest()
            require(
                label not in self._requests and label not in stages, "conflicting duplicate task"
            )
            stages[label] = key
            additions[key] = label
        self._seen.update(additions)
        self._requests.update(stages)
        self._last = tip
        return len(new)

    def _read(self, h, cached):
        require(token(h) in self._seen, "uncommitted result")
        d = self.db.record(h)
        for obj in d["files"].values():
            self.db.read(obj)
        return Result(h, self._seen[h], d["metrics"], d["files"], cached)

    def read(self, result, name):
        """Resolve the file via its original receipt, never through caller-owned metadata."""
        require(
            isinstance(result, Result) and token(result.revision) in self._seen, "unknown result"
        )
        record = self.db.record(result.revision)
        require(name in record["files"], "unknown attachment")
        return self.db.read(record["files"][name])

    def result(self, revision):
        """Reopen one archived result after checking its receipt and files."""
        return self._read(revision, True)

    def lineage(self, revision):
        """Return upstream stage records, once each in original commit order."""
        require(token(revision) in self._seen, "uncommitted result")
        pending = [revision]
        found = {}
        while pending:
            h = pending.pop()
            if h in found:
                continue
            entry = self.db.record(h)
            found[h] = entry["request"]
            pending.extend(entry["request"]["parents"].values())
        return [{"revision": k, **found[k]} for k in self._seen if k in found]

    def audit(self):
        """Reopen the entire chain and read all payload bytes once."""
        other = Campaign(self.db.root, parse(self._config), limit=self.db.limit)
        checked = set()
        for rev in other._seen:
            record = self.db.record(rev)
            for h in record["files"].values():
                if h not in checked:
                    self.db.read(h)
                    checked.add(h)
        require(
            self.db.head() == other._last and set(self._seen) <= set(other._seen),
            "branch moved during audit",
        )
        return dict(head=other._last, steps=len(other._seen), attachments=len(checked))

    def execute(self, stage, inputs, run, *, parents=None, verify=None):
        """Cache key = configuration, stage, explicit inputs and ordered named parents.

        verify(metrics) must return True for both fresh and cached results.
        Use a distinct seed or repeat number for independent repeats.
        """
        require(
            type(stage) is str
            and 0 < len(stage) <= 256
            and callable(run)
            and (verify is None or callable(verify))
            and not self._busy,
            "invalid or nested stage",
        )
        inputs = _json(inputs)
        parents = {} if parents is None else _valid(parents)
        require(
            all(isinstance(v, Result) for v in parents.values()), "parents must be previous results"
        )

        def valid(metrics):
            if verify is not None:
                require(verify(_json(metrics)) is True, "stage check failed")

        self._busy = True
        try:
            with self.db.exclusive():
                self.refresh()
                for result in parents.values():
                    dep = self._read(result.revision, True)
                    require(
                        dep.task == result.task
                        and canonical(dep.metrics) == canonical(result.metrics)
                        and dep.files == result.files,
                        "modified dependency",
                    )
                task = dict(
                    run=self._stamp,
                    stage=stage,
                    input=inputs,
                    parents={k: v.revision for k, v in parents.items()},
                )
                label = sha256(canonical(task)).hexdigest()
                if label in self._requests:
                    item = self._read(self._requests[label], True)
                    valid(item.metrics)
                    return item
                raw = run()
                if isinstance(raw, tuple):
                    require(len(raw) == 2, "expected metrics and attachments")
                    data, files = raw
                else:
                    data, files = raw, {}
                metrics = _json(data)
                require(
                    all(
                        type(b) is bytes and 0 < len(b) <= self.db.limit
                        for b in _valid(files).values()
                    ),
                    "attachments must be bounded nonempty bytes",
                )
                valid(metrics)
                ids = {k: self.db.write(v) for k, v in files.items()}
                h = self.db.save(
                    dict(
                        format="trial1",
                        request=task,
                        previous=self._last,
                        metrics=metrics,
                        files=ids,
                    )
                )
                self.db.publish(h, self._last)
                self._seen[h] = label
                self._requests[label] = h
                self._last = h
                return Result(h, label, metrics, ids.copy(), False)
        finally:
            self._busy = False
