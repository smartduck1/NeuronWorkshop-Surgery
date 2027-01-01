"""Forecast first token changes using only the baseline and two isolated weight edits."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def index(rows):
    out = {}
    for row in rows:
        uid = row["id"] + "/" + str(row["rep"])
        if uid in out or not row["scores"]:
            raise ValueError("Missing or duplicate run")
        for t, a, b, hi, lo in row["scores"]:
            if (
                t != a
                or a == b
                or not all(math.isfinite(v) for v in (hi, lo))
                or hi < lo - 1e-5
            ):
                raise ValueError("Invalid greedy top-two scores")
        out[uid] = row
    return out


def projected(x, a, b):
    """Compare only logits produced under exactly the same prefix. Return unsupported cases explicitly."""
    closest = None
    aligned = 0
    for j, (u, v, w) in enumerate(zip(x, a, b)):
        shared = set(u[1:3]) == set(v[1:3]) == set(w[1:3])
        single = v[0] != u[0] or w[0] != u[0]
        if shared:

            def gap(s, anchor=u[0]):
                return (s[3] - s[4]) * (1 if s[1] == anchor else -1)

            p = gap(v) + gap(w) - gap(u)
            aligned += 1
            if closest is None or p < closest[1]:
                closest = [j, p]
            if p < 0:
                return {
                    "step": j,
                    "kind": "single" if single else "mixed",
                    "rival": u[2],
                    "gap": p,
                    "aligned": aligned,
                    "risk": True,
                }
        if single:
            return {
                "step": j,
                "kind": "conflict" if shared else "unresolved",
                "rival": None,
                "gap": None,
                "aligned": aligned,
                "risk": not shared,
            }
    return {
        "step": None,
        "kind": "partial" if aligned < len(x) else "stable",
        "rival": None,
        "gap": None,
        "aligned": aligned,
        "risk": False,
        "closest": closest,
    }


def forecast(folder):
    files = [folder / f"run-{i}.json" for i in range(3)]
    views = [index(read(p)) for p in files]
    if not all(v.keys() == views[0].keys() for v in views):
        raise ValueError("Mismatched input sets")
    return {
        "sources": [digest(p) for p in files],
        "pred": {
            k: projected(*(v[k]["scores"] for v in views)) for k in sorted(views[0])
        },
    }


def freeze(folder):
    path = folder / "forecast.json"
    if path.exists():
        if read(path) != forecast(folder):
            raise ValueError("Prediction mismatch")
        return
    data = forecast(folder)
    with path.open("x") as f:
        json.dump(data, f, allow_nan=False)
    print(
        folder.name,
        "isolated edit forecast",
        len(data["pred"]),
        digest(path),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--wait",
        action="store_true",
        help="Wait for the three independent settings to finish",
    )
    args = parser.parse_args()
    if args.wait:
        until = time.monotonic() + 7200
        while not (args.folder / "run-2.json").exists():
            if time.monotonic() > until:
                raise TimeoutError(args.folder)
            time.sleep(2)
        time.sleep(0.5)
    freeze(args.folder)
