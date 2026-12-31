"""Compare two previously timed solver runs. Reject missing cases and unequal inputs."""

import argparse
import json
from pathlib import Path
import statistics


def load(folder):
    cfg = json.loads((folder / "config.json").read_bytes())
    table = {}
    for line in (folder / "times.jsonl").read_text().splitlines():
        v = json.loads(line)
        key = (v["method"], v["d"], v["n"])
        if key in table:
            raise ValueError("duplicate run cell")
        table[key] = v
    if not table:
        raise ValueError("empty run")
    return cfg, table


def results(ref, new, *, pilot=False):
    from safetensors.torch import load_file
    import torch

    a, x = load(ref)
    b, y = load(new)
    if not pilot and a != b:
        raise ValueError("unmatched settings")
    if set(x) != set(y):
        raise ValueError("unmatched workload")
    output = []
    for (name, d, n), p in x.items():
        q = y[name, d, n]
        if p["input"] != q["input"]:
            raise ValueError("different inputs")
        record = dict(method=name, d=d, n=n)
        if "error" in p or "error" in q:
            record.update(before_error=p.get("error"), after_error=q.get("error"))
            output.append(record)
            continue
        t = p["ns"]
        s = q["ns"]
        if not t or not s or min(t + s) <= 0:
            raise ValueError("missing or invalid elapsed time")
        if not pilot and (len(t) != a["repeat"] or len(s) != b["repeat"]):
            raise ValueError("missing measurements")
        old, now = statistics.median(t), statistics.median(s)
        record.update(
            speed=old / now,
            conservative=min(t) / max(s),
            before_ms=old / 1e6,
            after_ms=now / 1e6,
            before_ns=t,
            after_ns=s,
        )
        left, right = [load_file(folder / f"{name}_{d}_{n}.safetensors") for folder in (ref, new)]
        if set(left) != set(right):
            raise ValueError("mismatched outputs")
        for k, v in left.items():
            w = right[k]
            if (
                v.shape != w.shape
                or v.dtype != w.dtype
                or not torch.isfinite(v).all()
                or not torch.isfinite(w).all()
            ):
                raise ValueError("invalid outputs")
            if v.is_floating_point():
                delta = v.double() - w.double()
                stat = dict(
                    delta=float(delta.abs().max()),
                    relative=float(delta.norm() / v.double().norm().clamp_min(1e-12)),
                )
                if k == "residual":
                    stat.update(old=float(v.max()), new=float(w.max()))
                record[k] = stat
            else:
                record[k] = dict(compared=v.numel(), changed=int((v != w).sum()))
        output.append(record)
    return dict(config=a, pilot=pilot, measurements=output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--report", type=Path)
    a = p.parse_args()
    r = results(a.reference, a.candidate, pilot=a.pilot)
    for c in r["measurements"]:
        print(c["method"], c["d"], c["n"], end=" ")
        if "speed" in c:
            print(
                round(c["speed"], 1),
                "x",
                "relative",
                round(c["z"]["relative"], 8),
                "decision changes",
                c.get("observed", {}).get("changed", "n/a"),
                "max drive",
                round(c.get("drive", c["z"])["delta"], 6),
            )
        else:
            print("error", c.get("before_error"), c.get("after_error"))
    if a.report:
        with a.report.open("x", encoding="utf-8") as stream:
            json.dump(r, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
