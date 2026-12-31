"""Check a matching serial and packed anchor run against an independent SVD."""

from __future__ import annotations
import json, hashlib, argparse, statistics
from pathlib import Path
from solver_call import configure, make_data


def read(d):
    return json.loads((d / "config.json").read_bytes()), [
        json.loads(row) for row in (d / "times.jsonl").read_text().splitlines()
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("before", type=Path)
    p.add_argument("after", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--input", type=Path)
    a = p.parse_args()
    cfg, old = read(a.before)
    b, new = read(a.after)
    if cfg != b or not len(old) == len(new) == len(cfg["shapes"]) or cfg["real"] != bool(a.input):
        raise ValueError("unmatched settings")
    a.root = a.after
    a.seed = cfg["seed"]
    a.threads = cfg["threads"]
    np, torch = configure(a)
    from safetensors.numpy import load_file

    rows = []
    for (d, n, k), v, w in zip(cfg["shapes"], old, new):
        x, p, *_ = make_data(torch, a, d, max(n, k))
        x = x[:k]
        p = p[:n]
        key = hashlib.sha256(x.numpy().tobytes() + p.numpy().tobytes()).hexdigest()
        if not v["input"] == w["input"] == key:
            raise ValueError("data mismatch")
        if v["mode"] != "serial" or w["mode"] != "packed":
            raise ValueError("unexpected modes")
        X = x.double().numpy()
        P = p.double().numpy()
        _, s, V = np.linalg.svd(P, full_matrices=False)
        ridge = n * 0.05 * max((P**2).mean(), 1.0e-10)
        ideal = X - ((X @ V.T) * (s**2 / (s**2 + ridge))) @ V
        silent = X * (P == 0).all(0)
        use = np.linalg.norm(silent, axis=1) >= 0.25 * np.linalg.norm(X, axis=1)
        ideal[use] = silent[use]
        ideal /= np.sum(X * ideal, axis=1, keepdims=True)
        q = v["ns"]
        r = w["ns"]
        t = w["warm_ns"]
        if any(len(l) != cfg["repeat"] or min(l) <= 0 for l in [q, r, t]):
            raise ValueError("invalid measurements")
        row = dict(
            d=d,
            n=n,
            queries=k,
            before_ns=q,
            after_ns=r,
            warm_ns=t,
            speed=statistics.median(q) / statistics.median(r),
            conservative=min(q) / max(r),
            warm_speed=statistics.median(q) / statistics.median(t),
            factors=[v["factor_bytes"], w["factor_bytes"]],
            process_peaks=[v["peak_rss_bytes"], w["peak_rss_bytes"]],
        )
        for tag, src in (("before", a.before), ("after", a.after)):
            out = load_file(src / f"{d}_{n}_{k}.safetensors")
            A = out["direction"].astype(np.float64)
            if A.shape != X.shape or out["diagnostics"].shape != (k, 3):
                raise ValueError("wrong result shape")
            z = A @ P.T
            diagnostics = np.column_stack([np.sqrt((z**2).mean(1)), abs(z).max(1), (X * A).sum(1)])
            row[tag] = dict(
                relative=np.linalg.norm(A - ideal) / np.linalg.norm(ideal),
                max_target_error=abs(diagnostics[:, 2] - 1).max(),
                diagnostics_error=abs(diagnostics - out["diagnostics"]).max(),
                max_guard_rms=diagnostics[:, 0].max(),
            )
            if not np.isfinite(diagnostics).all() or row[tag]["max_target_error"] > 0.002:
                raise ValueError("bad response")
        rows.append(row)
        print(
            d,
            n,
            k,
            round(row["speed"], 1),
            "x incl setup",
            round(row["conservative"], 1),
            "x conservative",
            row["after"]["relative"],
        )
    with a.out.open("x") as f:
        json.dump(rows, f, indent=1, allow_nan=False)


if __name__ == "__main__":
    main()
