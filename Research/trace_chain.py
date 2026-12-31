"""Use Workshop Chain Trace, then intervene on each observed first break."""

from __future__ import annotations

import itertools

import torch
from study import (
    PAIR,
    SEEDS,
    chain_module,
    corpus,
    panels,
    predict,
    read,
    restore,
    setup,
    store,
)

BLOCKS = ("embedding", "hidden", "readout")


def grade(z, y):
    return z.argmax(1) == y


def reserve(x, y, start, end):
    """Give a current win priority if identical inputs demand incompatible labels."""
    original = grade(start, y)
    final = grade(end, y)
    lost = original & ~final
    key = [tuple(r) for r in x.tolist()]
    taken = {key[i]: int(y[i]) for i in final.nonzero().flatten().tolist()}
    incompatible = torch.tensor(
        [
            bool(lost[i]) and k in taken and taken[k] != int(y[i])
            for i, k in enumerate(key)
        ]
    )
    return {
        "before": original,
        "end": final,
        "lost": lost,
        "gained": final & ~original,
        "required": final | (lost & ~incompatible),
        "conflicts": incompatible,
    }


def ancestry(folder, seed):
    ref = read(folder / f"history/{seed}/manifest.json")
    return [
        (e["step"], restore(folder, e))
        for e in ref["entries"]
        if e["step"] <= ref["chosen"]
    ]


@torch.no_grad()
def explain(previous, broken, x, y):
    """All eight hybrids. Quantify drift for the true label against the observed new rival."""
    logits = []
    for mask in range(8):
        e, a, b = (broken if mask & (1 << i) else previous for i in range(3))
        h = torch.relu(a.a(e.embed(x).flatten(1)))
        logits.append(b.b(h))
    z = torch.stack(logits)
    ix = torch.arange(len(y))
    p = z.argmax(2)
    if not torch.equal(p[0], y) or (p[-1] == y).any():
        raise ValueError("Batch-dependent boundary requires fresh adjudication")
    good = z[:, ix, y]
    bad = z[:, ix, p[-1]]
    margin = (good - bad).double()
    shares = torch.zeros(3, len(y), dtype=torch.float64)
    for order in itertools.permutations(range(3)):
        node = 0
        for i in order:
            new = node | (1 << i)
            shares[i] += (margin[new] - margin[node]) / 6
            node = new
    if not torch.allclose(shares.sum(0), margin[7] - margin[0], atol=1e-6):
        raise ValueError("Margin accounting failed")

    # Exact change in each hidden channel's contribution, with output bias separate.
    def parts(m):
        h = m.hidden(x)
        w = m.b.weight[y] - m.b.weight[p[-1]]
        bias = m.b.bias[y] - m.b.bias[p[-1]]
        return h * w, bias

    lhs, b0 = parts(previous)
    rhs, b1 = parts(broken)
    d = rhs - lhs
    if not torch.allclose(
        (d.sum(1) + b1 - b0).double(), margin[7] - margin[0], atol=0.0001
    ):
        raise ValueError("Channel sum mismatch")
    worst = d.argmin(1)

    # Restore one channel's entire former contribution and re-run argmax over all outputs.
    def one(m):
        return m.hidden(x)[ix, worst, None] * m.b.weight[:, worst].T

    single = (z[7] - one(broken) + one(previous)).argmax(1) == y
    rows = []
    for j, label in enumerate(y.tolist()):
        fixes = [i for i in range(3) if p[7 ^ (1 << i), j] == label]
        rows.append(
            {
                "label": label,
                "rival": int(p[7, j]),
                "margin_from": float(margin[0, j]),
                "margin_to": float(margin[7, j]),
                "block_deltas": shares[:, j].tolist(),
                "dominant": int(shares[:, j].argmin()),
                "reverting_one_fixes": fixes,
                "hybrid_choices": p[:, j].tolist(),
                "worst_channel": int(worst[j]),
                "worst_delta": float(d[j, worst[j]]),
                "channel_alone_fixes": bool(single[j]),
            }
        )
    return rows


def trace_seed(folder, seed, data):
    module, sha = chain_module()
    history = ancestry(folder, seed)
    xs = panels(data)
    x, y = xs[:, 1:-1], xs[:, -1]
    logits = [predict(m, x) for _, m in history]
    flags = reserve(x, y, logits[0], logits[-1])
    lost = flags["lost"].nonzero().flatten().tolist()
    print(
        seed,
        "regressions",
        len(lost),
        "incompatible",
        int(flags["conflicts"].sum()),
        flush=True,
    )
    if not torch.equal(logits[0].argmax(1), logits[1].argmax(1)):
        raise ValueError("Split step needs separate alignment")
    nodes = []
    for i, (step, _) in enumerate(history):
        outs = logits[i].argmax(1).tolist()
        entries = [
            {
                "id": str(k),
                "context": "observed-window",
                "tokenizer": "byte127",
                "stop": "stop",
                "rubric": "exact-next-byte-" + str(int(y[k])),
                "free": True,
                "ok": outs[k] == int(y[k]),
                "answer": str(outs[k]),
                "ids": [outs[k]],
                "prompt_ids": x[k].tolist(),
            }
            for k in lost
        ]
        nodes.append(
            {
                "name": str(step),
                "parent": None if i == 0 else nodes[i - 1]["name"],
                "rows": entries,
            }
        )
    trace = module.trace(nodes)
    first = trace[-1]["first_losses"]
    lookup = {}
    for i in range(2, len(history)):
        when = history[i][0]
        group = [k for k in lost if int(first[str(k)]["first_observed_bad"]) == when]
        if not group:
            continue
        info = explain(history[i - 1][1], history[i][1], x[group], y[group])
        for k, row in zip(group, info, strict=True):
            row.update(
                id=k,
                first=when,
                last_episode=int(
                    trace[-1]["open_losses"][str(k)]["first_observed_bad"]
                ),
                side="old" if k < len(xs) // 2 else "new",
                conflict=bool(flags["conflicts"][k]),
            )
            lookup[k] = row
    choices = torch.stack([a.argmax(1) for a in logits])
    for k, row in lookup.items():
        row["path"] = choices[:, k].tolist()
    if set(lookup) != set(lost):
        raise ValueError("Trace missed an observed regression")
    return {
        "seed": seed,
        "module": sha,
        "blocks": BLOCKS,
        "steps": [int(s["name"]) for s in trace],
        "hashes": [s["hash"] for s in trace],
        "totals": {k: int(v.sum()) for k, v in flags.items()},
        "cases": [lookup[k] for k in lost],
    }


def run(folder):
    data = corpus(folder, pair=PAIR)
    for seed in SEEDS:
        out = folder / f"traces/{seed}.json"
        if not out.exists():
            store(out, trace_seed(folder, seed, data))


if __name__ == "__main__":
    run(setup(__doc__))
