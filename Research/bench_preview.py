"""Measure nonlinear edit forecasts against actual joint changes to a trained hidden and output layer."""

from copy import deepcopy
from statistics import median
from time import perf_counter

import torch
from anticipate import fingerprint
from cascade_preview import Cascade, Change
from repairs import windows
from study import PAIR, ROOT, file_hash, read, restore, setup, store


def mutate(m, proposal):
    for e in proposal:
        layer = m.a if e.layer == "in" else m.b
        if e.column == -1:
            layer.bias[e.row] += e.delta
        else:
            layer.weight[e.row, e.column] += e.delta


def proposals():
    g = torch.Generator().manual_seed(879163)

    def sample(k):
        return int(torch.randint(k, (1,), generator=g))

    for n in (1, 4, 12):
        for scale in (0.03, 0.3, 1.0):
            for _ in range(12):
                changes = []
                for i in range(n):
                    neuron = sample(320)
                    col = sample(256) if i % 3 else -1
                    changes.extend(
                        [
                            Change(
                                "in",
                                neuron,
                                col,
                                scale * float(torch.randn((), generator=g)),
                            ),
                            Change(
                                "out",
                                sample(128),
                                neuron,
                                scale * float(torch.randn((), generator=g)),
                            ),
                        ]
                    )
                yield changes


@torch.no_grad()
def run(folder):
    sample = ROOT / "sample"
    record = read(sample / "models.json")["anchor"]
    model = restore(sample, record).double()
    cx, y = windows(folder, PAIR, 32)
    x = cx[::8, -16:]
    y = y[::8]
    start = perf_counter()
    v = Cascade(model.embed(x).flatten(1), model.a, model.b)
    prep = 1000 * (perf_counter() - start)
    gold = v.ref.argmax(1)
    edits = list(proposals())
    start = perf_counter()
    previews = [v.preview(row).argmax(1) for row in edits]
    cost = 1000 * (perf_counter() - start)
    lock = folder / "forecast/cascade-lock.json"
    store(
        lock,
        {
            "source": record,
            "inputs": fingerprint(x),
            "forecasts": [fingerprint(u) for u in previews],
            "plan_seed": 879163,
        },
    )
    rows = []
    for batch, preview in zip(edits, previews, strict=True):
        linear = v.preview(batch, linear_approximation=True).argmax(1)
        actual = deepcopy(model)
        mutate(actual, batch)
        real = actual(x).argmax(1)
        lost = (gold == y) & (real != y)
        approx = (gold == y) & (linear != y)
        rows.append(
            {
                "connections": len(batch),
                "hash": fingerprint(real),
                "changed": int((gold != real).sum()),
                "loss": int(lost.sum()),
                "gain": int(((gold != y) & (real == y)).sum()),
                "disagree": int((preview != real).sum()),
                "linear_disagree": int((linear != real).sum()),
                "missed": int((lost & ~approx).sum()),
                "false": int((approx & ~lost).sum()),
            }
        )
    # Compare elapsed times for the exact same outputs. The direct timer excludes copying and mutation.
    direct = []
    cached = []
    models = []
    for batch in edits:
        edited = deepcopy(model)
        mutate(edited, batch)
        models.append(edited)
    for i in range(5):
        for run in [0, 1] if i % 2 == 0 else [1, 0]:
            t = perf_counter()
            if run == 0:
                for m in models:
                    m(x).argmax(1)
                direct.append(1000 * (perf_counter() - t))
            else:
                for change in edits:
                    v.preview(change).argmax(1)
                cached.append(1000 * (perf_counter() - t))
    result = {
        "lock": file_hash(lock),
        "rows": rows,
        "count": len(y),
        "milliseconds": {
            "cache_setup": prep,
            "initial_sweep": cost,
            "cached": cached,
            "forward": direct,
        },
    }
    store(folder / "forecast/cascade.json", result)
    print(
        "joint",
        len(rows),
        len(y),
        {
            k: sum(row[k] for row in rows)
            for k in (
                "changed",
                "loss",
                "gain",
                "disagree",
                "linear_disagree",
                "missed",
                "false",
            )
        },
        median(direct),
        median(cached),
    )


if __name__ == "__main__":
    root = setup(__doc__)
    if not (root / "forecast/cascade.json").exists():
        run(root)
