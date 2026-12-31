"""Exact, complete weight trails for many coordinates in a fixed branch.

Compare repeated Ledger.trace with building one Ledger.index and querying it.
Both are Workshop 207 APIs. The index includes a full live-model audit by
default, plus one snapshot per branch. All input and journal data stays local.
"""

from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys
import tempfile
import time
import torch
from safetensors.torch import load_file

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root))
from neuronkit.ledger import Ledger
from neuronkit.object_store import canonical


def states(source, seed):
    if source:
        return load_file(source)["states"]
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(10, 2560, generator=g).half()
    values = [x]
    for i in range(6):
        new = values[-1].clone()
        idx = torch.randperm(x.numel(), generator=g)[: 128 * (i + 1)]
        new.flatten()[idx] = torch.randn(len(idx), generator=g).half()
        values.append(new)
    return torch.stack(values)


def make(history, path):
    if not (history.ndim == 3 and len(history) > 1 and history.is_floating_point()):
        raise ValueError("provide a nonempty sequence of matrices")
    m, n = history.shape[1:]
    model = torch.nn.Linear(n, m, device="meta", bias=False)
    model.weight = torch.nn.Parameter(history[0].clone(), requires_grad=False)
    model.eval()
    db = Ledger.create(model, path, identity="locally captured history benchmark, unchecked")
    for i, v in enumerate(history[1:], 1):
        flat = v.flatten()
        idx = (model.weight.flatten() != flat).nonzero().flatten()
        if not len(idx):
            raise ValueError("unchanged step")
        db.commit({"weight": (idx, flat[idx])}, f"change {i}", unchecked=True)
        if not torch.equal(model.weight, v):
            raise AssertionError("incorrect stored weights")
    if not db.verify():
        raise AssertionError("failed audit")
    return db


def bench(db, counts, repeats, seed):
    index = db.index()
    width = db.model.weight.numel()
    order = torch.randperm(width, generator=torch.Generator().manual_seed(seed)).tolist()
    results = []
    for count in counts:
        if not 0 < count <= width:
            raise ValueError("out-of-range query count")
        targets = order[:count]

        def full():
            return [db.trace("weight", k) for k in targets]

        def snapshot():
            return db.index().trace_many("weight", targets)

        def prepared():
            return index.trace_many("weight", targets)

        if db.trace("weight", targets[0]) != index.trace("weight", targets[0]):
            raise AssertionError()
        row = {}
        want = None
        for r in range(repeats):
            jobs = [("serial", full), ("including_build", snapshot), ("prepared", prepared)]
            if r % 2:
                jobs.reverse()
            for k, fn in jobs:
                start = time.perf_counter()
                trails = fn()
                elapsed = time.perf_counter() - start
                if want is None:
                    want = canonical(trails)
                if canonical(trails) != want:
                    raise AssertionError("trail mismatch")
                row.setdefault(k, []).append(elapsed)
                if k == "serial":
                    print(count, r, "serial", round(elapsed, 4), flush=True)
        m = {k: statistics.median(v) for k, v in row.items()}
        rates = {k: m["serial"] / v for k, v in m.items() if k != "serial"}
        results.append(
            dict(
                lookups=count,
                writes=index.total,
                history=len(index.edited) - 1,
                observations=sum(map(len, trails)),
                equal=True,
                seconds=row,
                median=m,
                ratios=rates,
                signature=hashlib.sha256(want).hexdigest(),
            )
        )
        print("lookups", count, rates, flush=True)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--input", type=Path)
    p.add_argument("--seed", type=int, default=120879)
    p.add_argument("--counts", type=int, nargs="+", default=(8, 64, 512))
    p.add_argument("--repeats", type=int, default=3)
    a = p.parse_args()
    with tempfile.TemporaryDirectory() as d:
        db = make(states(a.input, a.seed), Path(d) / "journal")
        rows = bench(db, a.counts, a.repeats, a.seed)
    with a.output.open("x", encoding="utf-8") as f:
        json.dump(rows, f, indent=1, allow_nan=False)
