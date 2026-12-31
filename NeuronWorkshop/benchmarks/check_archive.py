"""Compare only matched, verified writes. See archive.py for workload settings."""

from __future__ import annotations
import argparse, json
from pathlib import Path


def compare(*records):
    modes = ("factors", "slices", "journal")
    if len(records) != 3 or {q["mode"] for q in records} != set(modes):
        raise ValueError("need three format runs")
    a, b, c = ({q["mode"]: q for q in records}[k] for k in modes)
    parity = ("shape", "threads", "steps", "repeats", "warmup", "pattern")
    if any(a[k] != b[k] or a[k] != c[k] for k in parity):
        raise ValueError("different workload")
    results = []
    for runs in zip(a["records"], b["records"], c["records"], strict=True):
        if len({row["cells"] for row in runs}) != 1:
            raise ValueError("different case count")
        if any(len(row["runs"]) != a["repeats"] for row in runs):
            raise ValueError("missing runs")
        series = [item for row in runs for item in row["runs"]]
        if any(
            r["verified"] is not True or min(r["bytes"], r["open"], r["create"]) <= 0
            for r in series
        ):
            raise ValueError("failed verification")
        if len({r["target"] for r in series}) != 1:
            raise ValueError("stored weights differ across implementations")
        import statistics

        def metric(k):
            return {
                name: statistics.median(z[k] for z in row["runs"]) for name, row in zip(modes, runs)
            }

        table = {k: metric(k) for k in ("bytes", "open", "create")}
        ratios = {k: {tag: q[tag] / q["journal"] for tag in modes[:-1]} for k, q in table.items()}
        results.append(dict(cells=runs[0]["cells"], ratios=ratios, medians=table, identical=True))
    if not results:
        raise ValueError("empty benchmark")
    return dict(**{k: a[k] for k in parity}, results=results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path, nargs=3)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    info = compare(*[json.loads(q.read_bytes()) for q in a.input])
    with a.out.open("x", encoding="utf-8") as f:
        json.dump(info, f, indent=1, allow_nan=False)
    for row in info["results"]:
        print(row["cells"], row["medians"]["bytes"], row["ratios"]["bytes"])
