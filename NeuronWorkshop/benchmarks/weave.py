"""Time an exact joint readout search, including building and checking the plan.

Compare against batched, exhaustive matrix multiplication and an
exhaustive scan of precomputed local responses. The second reference
assumes the local measurements are free. Both references verify the
same maximum integer objective. The problem is synthetic and sparse.
Do not extrapolate this result to dense heads or full inference.
"""

from __future__ import annotations
from pathlib import Path
from argparse import ArgumentParser
import json, sys, statistics, time
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neuronkit import weave, scope_grid


def local(case):
    p = case.panel
    x = p.states[p.split == 0]
    labels = p.accepted[p.split == 0]
    d = x.shape[1]
    plan = scope_grid.plan(scope_grid.support(x), len(case.options) + 1)
    results = torch.stack(
        [weave.evidence(x, labels, case.materialize(h))["correct"] for h in plan.settings]
    )
    plan.verify(results)
    tables = []
    for g in plan.groups:
        values = results[:, g.rows][g.first]
        table = values.long().sum(1) * (d + 1)
        table[(~values & values[0]).any(1)] = -(1 << 32)
        tables.append((g.columns, table))
    return tables


def exhaustive(case, chunk, tables=None):
    p = case.panel
    x = p.states[p.split == 0]
    labels = p.accepted[p.split == 0]
    reference = weave.evidence(x, labels, p.weight)["correct"]
    n, d = x.shape
    levels = case.levels().transpose(1, 2).contiguous()
    l = len(levels)
    basis = l ** torch.arange(d)
    best = -1
    count = 0
    columns = torch.arange(d)
    rows = torch.arange(n)
    for a in range(0, l**d, chunk):
        indices = torch.arange(a, min(a + chunk, l**d))
        v = (indices[:, None] // basis) % l
        score = -v.ne(0).sum(1)
        if tables is None:
            bank = levels[v, columns]
            logits = x @ bank
            y = logits.argmax(-1)
            hit = labels[rows, y]
            score += hit.sum(1) * (d + 1)
            score[(~hit & reference).any(1)] = -(1 << 32)
        else:
            for keys, table in tables:
                pos = v[:, keys[0]]
                for key in keys[1:]:
                    pos = pos * l + v[:, key]
                score += table[pos]
        value = int(score.max())
        if value > best:
            best = value
            count = 0
        if value == best:
            count += int((score == value).sum())
    return dict(net=best, ties=count)


def run(columns=7, repeats=3, threads=1, chunk=8192, seed=461926):
    if not (
        5 <= columns <= 13 and 1 <= repeats <= 30 and 1 <= threads <= 32 and 1 <= chunk <= 16384
    ):
        raise ValueError("outside benchmark limits")
    torch.set_num_threads(threads)
    case = weave.demo(seed, columns)
    tables = local(case)

    def joint():
        w, log = weave.choose(case)
        assert torch.equal(w, case.materialize(torch.tensor(log["levels"])))
        return dict(
            net=log["cost"]["net"], schedule=log["schedule"], checks=log["verified_mixtures"]
        )

    actions = dict(
        dense=lambda: exhaustive(case, chunk),
        precomputed=lambda: exhaustive(case, chunk, tables),
        joint=joint,
    )
    # Small warm-up in the same process. Never add pauses to the measured path.
    tiny = weave.demo(seed, 5)
    exhaustive(tiny, chunk)
    exhaustive(tiny, chunk, local(tiny))
    joint()
    records = {k: [] for k in actions}
    final = {}
    for j in range(repeats):
        keys = list(actions)
        if j % 2:
            keys.reverse()
        for k in keys:
            tick = time.perf_counter()
            result = actions[k]()
            elapsed = time.perf_counter() - tick
            if k in final:
                assert result == final[k]
            final[k] = result
            records[k].append(elapsed)
            print(j, k, round(elapsed, 5), result["net"], flush=True, file=sys.stderr)
        assert len({v["net"] for v in final.values()}) == 1
        assert final["dense"]["ties"] == final["precomputed"]["ties"]
    med = {k: statistics.median(v) for k, v in records.items()}
    return dict(
        source="synthetic",
        columns=columns,
        choices=4**columns,
        settings=final["joint"]["schedule"]["runs"],
        threads=threads,
        seed=seed,
        chunk=chunk,
        repeats=repeats,
        observed=final,
        times=records,
        median_seconds=med,
        ratios={k: med[k] / med["joint"] for k in ["dense", "precomputed"]},
        caveat="Precomputed scan excludes table construction. Joint includes support checks and ten extra mixtures.",
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--columns", type=int, default=7)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--chunk", type=int, default=8192)
    p.add_argument("--seed", type=int, default=461926)
    p.add_argument("--out", type=Path)
    args = vars(p.parse_args())
    path = args.pop("out")
    if path is not None and path.exists():
        raise SystemExit("choose a new output file")
    result = run(**args)
    payload = json.dumps(result, indent=2, allow_nan=False)
    if path:
        with path.open("x", encoding="utf-8") as f:
            f.write(payload + "\n")
    print(payload)
