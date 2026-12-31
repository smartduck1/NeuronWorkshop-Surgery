"""Use subsequent observed characters to revise a veto in five passes. Freeze before later speeches."""

import torch
from counterpath import solve_limits, tally
from crossbook import KNOWN, advice, extra
from repairs import windows
from speechtest import blocks, getfile, options
from study import (
    PAIR,
    SEEDS,
    chain_module,
    file_hash,
    freeze,
    predict,
    read,
    restore,
    setup,
    store,
)


def diagnose(s, x, y, guard, before):
    tracer, _ = chain_module()
    ix = ((guard.argmax(1) == y) & (before.argmax(1) != y)).nonzero().flatten()
    if not len(ix):
        return []
    ids = ix.tolist()
    nodes = []
    delta = before[ix] - guard[ix]
    for j in range(9):
        choice = (guard[ix] + delta * (j / 8)).argmax(1).tolist()
        nodes.append(
            {
                "name": str(j),
                "parent": str(j - 1) if j else None,
                "rows": [
                    {
                        "id": str(k),
                        "prompt_ids": x[k].tolist(),
                        "context": "observed-32",
                        "tokenizer": "byte127",
                        "rubric": f"exact-next-{int(y[k])}",
                        "free": True,
                        "stop": "stop",
                        "ok": p == int(y[k]),
                        "answer": str(p),
                        "ids": [p],
                    }
                    for k, p in zip(ids, choice, strict=True)
                ],
            }
        )
    traced = tracer.trace(nodes)[-1]["first_losses"]
    failures = []
    for j, k in enumerate(ids):
        path = [n["rows"][j]["ids"][0] for n in nodes]
        predicted = path[-1]
        restored = before[k].clone()
        restored[predicted] = guard[k, predicted]
        failures.append(
            {
                "seed": s,
                "position": k,
                "path": path,
                "first": int(traced[str(k)]["first_observed_bad"]),
                "target": int(y[k]),
                "revert_restores": int(restored.argmax()) == int(y[k]),
                "margin": float(guard[k, y[k]] - guard[k, predicted]),
                "boost": float(delta[j, predicted]),
            }
        )
    return failures


def features(m, x):
    return torch.cat([m.signals(t)[2] for t in x.split(1024)])


def constraints(m, x, y, b, d):
    # Since only one proposal can be positive, a smaller boost cannot introduce
    # a different rival. Keep both endpoints of every correctness transition.
    left = b.argmax(1) == y
    right = (b + d).argmax(1) == y
    mask = left ^ right
    if not mask.any():
        return []
    return [(features(m, x[mask]), b[mask], d[mask], y[mask])]


def train(m, rows, mu):
    h, b, d, y = [torch.cat(v) for v in zip(*rows, strict=True)]
    w, bias, _ = solve_limits(
        h.numpy(), b.numpy(), d.numpy(), y.numpy(), mu, inhibit=True
    )
    m.veto.weight.copy_(torch.from_numpy(w))
    m.veto.bias.copy_(torch.from_numpy(bias))
    if not torch.equal((b + torch.relu(d - torch.relu(m.veto(h)))).argmax(1), y):
        raise ValueError("Incompatible observations")
    return len(y)


def update(folder, s, prior, known, early):
    m = restore(folder, prior)
    parent = restore(
        folder, read(folder / "selfrepair/last-lock.json")["models"][str(s)]["inhibit"]
    )
    mu = (
        features(m, windows(folder, PAIR, 32, "calibration")[0])
        .double()
        .mean(0)
        .numpy()
    )
    rows = []
    for xx, yy, dd, _ in known:
        rows += constraints(m, xx, yy, predict(parent, xx), dd)
    x, y, d, z = early
    b = predict(parent, x)
    before = options(m, x, z, d)[0]
    trace = diagnose(s, x, y, b, before)
    checks = []
    for j in range(5):
        span = slice(j * 10240, (j + 1) * 10240)
        xx, yy, bb, dd = x[span], y[span], b[span], d[span]
        logits = options(m, xx, z[span], dd)[0]
        pre = tally(bb, before[span], logits, yy)
        # Now the block has ended and its observed continuations become available.
        rows += constraints(m, xx, yy, bb, dd)
        count = train(m, rows, mu)
        record = dict(
            freeze(folder, m, f"feedback/{s}/pass{j + 1}"), kind="transfer", context=32
        )
        m = restore(folder, record)
        seen = slice(0, span.stop)
        fixed = options(m, x[seen], z[seen], d[seen])[0]
        post = tally(b[seen], before[seen], fixed, y[seen])
        if post["missed"]:
            raise ValueError("Replay failed")
        checks.append(
            {
                "before_feedback": pre,
                "after_feedback": post,
                "constraints": count,
                "checkpoint": record,
            }
        )
    tests = []
    for xx, yy, dd, zz in known:
        old = predict(parent, xx)
        new = options(m, xx, zz, dd)[0]
        v = tally(old, old + dd, new, yy)
        if v["missed"]:
            raise ValueError("Known panel changed")
        tests.append(v)
    xx, yy, _, _ = known[-1]
    ids = [c["id"] for c in read(folder / f"selfrepair/{s}/fitting.json")["cases"]]
    for batch in (1, 31, 1024):
        if not torch.equal(predict(m, xx[ids], batch).argmax(1), yy[ids]):
            raise ValueError("Lost a traced decision")
    return {"cases": trace, "passes": checks, "known": tests}


@torch.no_grad()
def run(folder):
    src = getfile(folder, False)
    reader = restore(folder, read(folder / "selfrepair/reader.json")["checkpoint"])
    prior = read(folder / "selfrepair/transfer-lock.json")["models"]
    known = [extra(folder, pair, reader) for pair in KNOWN]
    early = torch.cat([a for _, a in blocks(folder, src)])
    if len(early) != 51200:
        raise ValueError("Unexpected initial panel length")
    xx, yy = early[:, :32], early[:, 32]
    z = predict(reader, xx, 256)
    models = {}
    for s in SEEDS:
        p = folder / f"feedback/{s}/results.json"
        if not p.exists():
            store(p, update(folder, s, prior[str(s)], known, (xx, yy, advice(z), z)))
        result = read(p)
        models[s] = result["passes"][-1]["checkpoint"]
        print(
            "Feedback",
            s,
            len(result["cases"]),
            result["passes"][-1]["after_feedback"]["wins"],
            flush=True,
        )
    lock = folder / "feedback/lock.json"
    store(
        lock,
        {
            "models": models,
            "primary": "revised",
            "reference": "inhibit",
            "rule": "All 1901 onward, first 2048 windows each, exclude any exact 32-character context in fitting books or earlier addresses",
            "source": file_hash(src),
        },
    )
    panels = list(blocks(folder, src, later=True))
    raw = torch.cat([a for _, a in panels])
    x, y = raw[:, :32], raw[:, 32]
    scores = {}
    for s in SEEDS:
        parent = restore(
            folder,
            read(folder / "selfrepair/last-lock.json")["models"][str(s)]["inhibit"],
        )
        b = predict(parent, x)
        old = predict(restore(folder, prior[str(s)]), x, 256)
        after = predict(restore(folder, models[s]), x, 256)
        by_speech = {}
        i = 0
        for name, part in panels:
            sl = slice(i, i + len(part))
            by_speech[name] = tally(b[sl], old[sl], after[sl], y[sl])
            i += len(part)
        scores[s] = {
            "revised": tally(b, old, after, y),
            "against_frozen": tally(old, old, after, y),
            "per_address": by_speech,
        }
        print(
            "Later addresses",
            s,
            len(y),
            scores[s]["revised"]["wins"],
            scores[s]["revised"]["losses"],
            flush=True,
        )
    store(folder / "feedback/fresh.json", {"lock": file_hash(lock), "scores": scores})


if __name__ == "__main__":
    run(setup(__doc__))
