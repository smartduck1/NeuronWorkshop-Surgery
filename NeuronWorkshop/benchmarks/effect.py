"""Time full cluster-paired reports with two different uncertainty algorithms.

Both methods should match every changed grade and group count. The
v206 comparison samples a Monte Carlo percentile interval. The newer
method calculates the empirical equal-size bootstrap law with polynomial
convolution. Compare interval endpoints explicitly, not by seed equality.
"""

from pathlib import Path
import argparse, importlib.util, hashlib
import random, time, platform, statistics, json


def load(p, key):
    spec = importlib.util.spec_from_file_location(key, p)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    return tool


def main():
    pa = argparse.ArgumentParser(description=__doc__)
    pa.add_argument("reference", type=Path, help="Root of extracted previous version")
    pa.add_argument("out", type=Path)
    pa.add_argument("--groups", type=int, default=1024)
    pa.add_argument("--size", type=int, default=2)
    pa.add_argument("--draws", type=int, default=3000)
    pa.add_argument("--repeats", type=int, default=3)
    pa.add_argument("--warmup", type=int, default=1)
    pa.add_argument("--seed", type=int, default=311051)
    pa.add_argument("--unequal", action="store_true")
    pa.add_argument("--variants", type=int, default=1)
    pa.add_argument("--arrays", action="store_true")
    a = pa.parse_args()
    if (
        a.variants < 1
        or a.groups < 2
        or a.repeats < 1
        or a.draws < 100
        or a.warmup < 0
        or a.size < 1
        or a.out.exists()
    ):
        raise ValueError("use a fresh destination and positive settings")
    q = Path(__file__).resolve().parents[1] / "neuronkit" / "effects.py"
    p = a.reference / "neuronkit" / "thought.py"
    prior = load(p, "prior").paired_effect
    current = load(q, "current")
    after = current.paired_labels
    import numpy as np

    rng = random.Random(a.seed)
    # Adjacent questions share difficulty, and observations in the same
    # scene are always resampled together. Default inputs are native lists.
    items = []
    b = []
    c = []
    y = []
    for i in range(a.groups):
        hard = rng.random()
        for _ in range(a.size + (i % 3 if a.unequal else 0)):
            items.append(i)
            y.append(rng.randrange(12))
            b.append((y[-1] + int(rng.random() < 0.10 + 0.22 * hard)) % 12)
            c.append((y[-1] + int(rng.random() < 0.04 + 0.20 * hard)) % 12)
    choices = [c]
    for j in range(1, a.variants):
        choices.append([(i + int(rng.random() < 0.14)) % 12 for i in y])
    if a.arrays:
        b, y, items = map(np.asarray, (b, y, items))
        choices = list(map(np.asarray, choices))
    elapsed = {k: [] for k in ("old", "new")}
    for i in range(-a.warmup, a.repeats):
        pair = {}
        for k in ["old", "new"] if i % 2 else ["new", "old"]:
            fn = prior if k == "old" else after
            t = time.perf_counter_ns()
            if k == "new" and a.variants > 1:
                base = current.Cohort(b, y, items)
                z = [base.score(x, seed=a.seed, draws=a.draws) for x in choices]
            else:
                z = [fn(b, x, y, items, seed=a.seed, draws=a.draws) for x in choices]
            ms = (time.perf_counter_ns() - t) * 1e-6
            pair[k] = z
            if i >= 0:
                elapsed[k].append(ms)
        runs = pair
        for v in range(a.variants):
            pair = {k: r[v] for k, r in runs.items()}
            for field in ["n", "groups", "before", "after", "gained", "lost"]:
                if pair["old"][field] != pair["new"][field]:
                    raise ValueError(f"disagree on {field}")
            if abs(pair["old"]["points"] - pair["new"]["points"]) > 0.000501:
                raise ValueError("point estimate")
        pair = {k: r[0] for k, r in runs.items()}
        print(i, {k: round(v[-1], 4) for k, v in elapsed.items() if v}, flush=True)
    middle = {k: statistics.median(v) for k, v in elapsed.items()}
    ratio = middle["old"] / middle["new"]
    low = min(elapsed["old"]) / max(elapsed["new"])
    record = dict(
        system=platform.system(),
        python=platform.python_version(),
        numpy=np.__version__,
        config={k: v for k, v in vars(a).items() if k not in ("reference", "out")},
        cases=len(y),
        comparisons=[
            dict(
                prior=o["interval"],
                current=z["interval"],
                changed=z["changed"],
                points=z["points"],
                wins=len(z["gained"]),
                losses=len(z["lost"]),
            )
            for o, z in zip(runs["old"], runs["new"])
        ],
        times_ms=elapsed,
        median_ms=middle,
        ratio=ratio,
        minimum_ratio=low,
        intervals={k: v["interval"] for k, v in pair.items()},
        new_method=pair["new"]["method"],
        points=pair["new"]["points"],
        wins=len(pair["new"]["gained"]),
        losses=len(pair["new"]["lost"]),
        source=[hashlib.sha256(f.read_bytes()).hexdigest() for f in (p, q, Path(__file__))],
    )
    with a.out.open("x", encoding="utf8") as f:
        json.dump(record, f, indent=2, allow_nan=False)
    print(
        "median ratio",
        round(ratio, 2),
        "conservative",
        round(low, 2),
        "intervals",
        record["intervals"],
        flush=True,
    )


if __name__ == "__main__":
    main()
