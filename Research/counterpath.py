"""Audit the former blind panels, then learn a signed constraint on the corrective pathway."""

from __future__ import annotations

import numpy as np
import torch
from repairs import windows
from scipy.optimize import minimize
from study import (
    BLIND,
    PAIR,
    SEEDS,
    chain_module,
    corpus,
    file_hash,
    freeze,
    predict,
    read,
    restore,
    setup,
    store,
)
from threshold import ADDED, LAST_PAIR, NEW_PAIR, Rectified
from torch import nn

KNOWN = (PAIR, BLIND, NEW_PAIR, LAST_PAIR)
FRESH = (
    ("burgess-busterbrown", "chesterton-ball"),
    ("milton-paradise", "whitman-leaves"),
    ("blake-poems", "shakespeare-caesar"),
)
MODES = ("shared", "independent")
OFFSET = 0.35


class Checked(Rectified):
    """The second readout can only reduce a proposed boost. No labels or case IDs at inference."""

    def __init__(self, mode):
        super().__init__()
        if mode not in (*MODES, "inhibit"):
            raise ValueError(mode)
        self.inhibit = mode == "inhibit"
        self.confirm = nn.Linear(ADDED, 128)
        self.view = nn.Linear(512, ADDED) if mode == "independent" else None

    def signals(self, x):
        h = self.hidden(x)
        parent = self.b(h[:, :320])
        boost = torch.relu(self.c(h[:, 320:]))
        second = (
            h[:, 320:]
            if self.view is None
            else torch.relu(self.view(self.embed(x).flatten(1)))
        )
        return parent, boost, second

    def forward(self, x):
        parent, boost, second = self.signals(x)
        if self.inhibit:
            return parent + torch.relu(boost - torch.relu(self.confirm(second)))
        return parent + torch.minimum(boost, torch.relu(self.confirm(second)))


@torch.no_grad()
def make_guard(base, cal, seed, mode):
    with torch.random.fork_rng():
        torch.manual_seed(seed + 39001)
        net = Checked(mode)
    for name in ("embed", "a", "b", "c"):
        getattr(net, name).load_state_dict(getattr(base, name).state_dict())
    if net.view is not None:
        pre = net.embed(cal).flatten(1) @ net.view.weight.T
        net.view.bias.copy_(-torch.quantile(pre, 0.92, dim=0))
    return net.eval()


def solve_limits(x, b, d, y, mu, *, inhibit=False):
    # For the true class preserve the existing boost whenever it was needed.
    # On a false rival that can defeat the unmodified true logit, require a veto.
    n, vocab = b.shape
    ref = b[np.arange(n), y]
    proposed = b + d
    current = proposed.argmax(1)
    native = b.argmax(1)
    if not np.all((native == y) | (current == y)):
        raise ValueError("Only previously correct decisions belong in the repair set")
    weights = np.zeros((vocab, x.shape[1]))
    offset = 0.025 if inhibit else OFFSET
    cases = []
    for k in range(vocab):
        pos = (y == k) & (native != y)
        neg = (y != k) & (d[:, k] > 0) & (proposed[:, k] >= ref - 0.001)
        if inhibit:
            pos, neg = neg, pos
        use = pos | neg
        if not pos.any():
            continue
        sign = np.where(pos[use], 1.0, -1.0)
        features = x[use].astype(np.float64) - mu
        norm = np.linalg.norm(features, axis=1)
        if norm.min() <= 1e-9:
            raise ValueError("Constant hidden state")
        A = (features / norm[:, None]) * sign[:, None]
        lift = np.maximum(0, proposed[use, k] - ref[use]) if inhibit else d[use, k]
        target = np.where(pos[use], offset + lift + 0.015, offset - 0.015) * sign / norm
        gram = A @ A.T

        def obj(a, G=gram, rhs=target):
            g = G @ a
            return 0.5 * (g @ a) - rhs @ a, g - rhs

        res = minimize(
            obj,
            np.zeros(len(A)),
            method="L-BFGS-B",
            jac=True,
            bounds=[(0, None)] * len(A),
            options={"ftol": 1e-14, "gtol": 1e-10, "maxiter": 500},
        )
        w = res.x @ A
        slack = (A @ w - target) * norm
        if not np.isfinite(slack).all() or slack.min() < -0.005:
            raise ValueError("Infeasible channel constraints")
        weights[k] = w
        cases.append([k, int(pos.sum()), int(neg.sum())])
    return weights, -offset - weights @ mu, cases


@torch.no_grad()
def panel(net, x):
    base = []
    gain = []
    for chunk in x.split(1024):
        h = net.hidden(chunk)
        base.append(net.b(h[:, :320]))
        gain.append(torch.relu(net.c(h[:, 320:])))
    return torch.cat(base), torch.cat(gain)


def tally(baseline, old, new, y):
    a = baseline.argmax(1) == y
    b = old.argmax(1) == y
    c = new.argmax(1) == y
    return {
        "n": len(y),
        "native": int(a.sum()),
        "prior": int(b.sum()),
        "now": int(c.sum()),
        "required": int((a | b).sum()),
        "missed": int(((a | b) & ~c).sum()),
        "old_losses": int((a & ~b).sum()),
        "recovered": int((a & ~b & c).sum()),
        "old_wins": int((~a & b).sum()),
        "wins_retained": int((~a & b & c).sum()),
        "losses": int((a & ~c).sum()),
        "wins": int((~a & c).sum()),
        "dropped": int((b & ~c).sum()),
        "nll": [
            float(torch.nn.functional.cross_entropy(z, y)) for z in (baseline, old, new)
        ],
    }


@torch.no_grad()
def trace_flips(seed, x, y, net, b, d):
    tracer, _ = chain_module()
    z = b + d
    changed = ((b.argmax(1) == y) ^ (z.argmax(1) == y)).nonzero().flatten()
    cases = changed.tolist()
    if not cases:
        return []
    nodes = []
    for i in range(9):
        v = b[changed] + i / 8 * d[changed]
        out = v.argmax(1).tolist()
        nodes.append(
            {
                "name": str(i),
                "parent": str(i - 1) if i else None,
                "rows": [
                    {
                        "id": str(k),
                        "prompt_ids": x[k].tolist(),
                        "context": "observed-32",
                        "tokenizer": "byte127",
                        "rubric": f"exact-next-{int(y[k])}",
                        "free": True,
                        "stop": "stop",
                        "ok": idx == int(y[k]),
                        "answer": str(idx),
                        "ids": [idx],
                    }
                    for k, idx in zip(cases, out, strict=True)
                ],
            }
        )
    trace = tracer.trace(nodes)
    records = []
    h = net.hidden(x[changed])[:, 320:]
    for j, k in enumerate(cases):
        left = int(b[k].argmax())
        right = int(z[k].argmax())
        decision = int(y[k])
        loss = decision == left
        paths = [r["rows"][j]["ids"][0] for r in nodes]
        if loss:
            first = int(trace[-1]["first_losses"][str(k)]["first_observed_bad"])
        else:
            first = next(i for i, t in enumerate(paths) if t == decision)
        reset = z[k].clone()
        reset[right] = b[k, right]
        # Only change the new winner's single most positive incoming connection.
        contribution = net.c.weight[right] * h[j]
        best = int(contribution.argmax())
        single = z[k].clone()
        single[right] = b[k, right] + torch.relu(
            net.c(h[j])[right] - contribution[best]
        )
        lead = float(b[k, left] - b[k, right])
        lift = float(d[k, right] - d[k, left])
        if lift <= 0 or lead > lift + 1e-5:
            raise ValueError("Contradictory transition")
        records.append(
            {
                "seed": seed,
                "id": k,
                "book": LAST_PAIR[int(k >= len(x) // 2)],
                "target": decision,
                "loss": loss,
                "left": left,
                "right": right,
                "path": paths,
                "first": first,
                "lead": lead,
                "net_boost": lift,
                "crossing": lead / lift,
                "reset_to_left": int(reset.argmax()) == left,
                "neuron": best + 320,
                "contribution": float(contribution[best]),
                "one_to_left": int(single.argmax()) == left,
            }
        )
    return records


@torch.no_grad()
def fit(folder, seed, modes=MODES):
    node = read(folder / "evaluation/rectified-lock.json")["models"][str(seed)]
    base = restore(folder, node["rectified"])
    anchor = restore(folder, node["anchor"])
    records = []
    xx = []
    yy = []
    bb = []
    dd = []
    checks = []
    for pair in KNOWN:
        x, y = windows(folder, pair, 32)
        b, d = panel(base, x)
        if not torch.equal(b.argmax(1), predict(anchor, x[:, -16:]).argmax(1)):
            raise ValueError("Reference choices differ")
        if pair == LAST_PAIR:
            records = trace_flips(seed, x, y, base, b, d)
        mask = (b.argmax(1) == y) | ((b + d).argmax(1) == y)
        xx.append(x[mask])
        yy.append(y[mask])
        bb.append(b[mask])
        dd.append(d[mask])
        checks.append((x, y, b, b + d))
    cal, _ = windows(folder, PAIR, 32, "calibration")
    result = {"seed": seed, "cases": records}
    xs = torch.cat(xx)
    for mode in modes:
        m = make_guard(base, cal, seed, mode)
        mu = (
            torch.cat([m.signals(t)[2] for t in cal.split(1024)])
            .double()
            .mean(0)
            .numpy()
        )
        h = torch.cat([m.signals(t)[2] for t in xs.split(1024)]).numpy()
        w, bias, stats = solve_limits(
            h,
            torch.cat(bb).numpy(),
            torch.cat(dd).numpy(),
            torch.cat(yy).numpy(),
            mu,
            inhibit=mode == "inhibit",
        )
        m.confirm.weight.copy_(torch.from_numpy(w))
        m.confirm.bias.copy_(torch.from_numpy(bias))
        r = freeze(folder, m, f"selfrepair/{seed}/{mode}")
        r.update(kind="checked", context=32, mode=mode)
        restored = restore(folder, r)
        after = []
        for x, y, b, prior in checks:
            score = predict(restored, x)
            row = tally(b, prior, score, y)
            if row["missed"] or not torch.isfinite(score).all():
                raise ValueError("Guard dropped a demonstrated win")
            after.append(row)
        for batch in (1, 31):
            # Protect every historical success, including incidental new wins.
            if not torch.equal(predict(restored, xs, batch).argmax(1), torch.cat(yy)):
                raise ValueError("Layout-dependent protected prediction")
        x, y, _, _ = checks[-1]
        post = predict(restored, x)
        for c in records:
            c[mode] = int(post[c["id"]].argmax())
        result[mode] = {"checkpoint": r, "stats": stats, "known": after}
        print("protected", seed, mode, sum(c["required"] for c in after), flush=True)
    return result


def run(folder):
    corpus(folder, pair=PAIR)
    for seed in SEEDS:
        dest = folder / f"selfrepair/{seed}/fitting.json"
        if not dest.exists():
            store(dest, fit(folder, seed))
    models = {
        str(s): {
            k: read(folder / f"selfrepair/{s}/fitting.json")[k]["checkpoint"]
            for k in MODES
        }
        for s in SEEDS
    }
    # Nothing from these books contributes to the fit or a model selection step.
    lock = folder / "selfrepair/seal.json"
    store(
        lock,
        {
            "models": models,
            "pairs": FRESH,
            "primary": "independent",
            "secondary": "shared",
            "metrics": "top-1 vs frozen anchor and previous revision, counts and NLL",
        },
    )
    all_scores = {}
    for pair in FRESH:
        x, y = windows(folder, pair, 32)
        bucket = {}
        for s in SEEDS:
            node = read(folder / "evaluation/rectified-lock.json")["models"][str(s)]
            parent = restore(folder, node["rectified"])
            native, delta = panel(parent, x)
            old = native + delta
            bucket[s] = {}
            for k, ck in models[str(s)].items():
                z = predict(restore(folder, ck), x)
                bucket[s][k] = tally(native, old, z, y)
        all_scores["+".join(pair)] = bucket
        print("unseen", pair, flush=True)
    store(
        folder / "selfrepair/fresh.json",
        {"lock": file_hash(lock), "scores": all_scores},
    )


if __name__ == "__main__":
    run(setup(__doc__))
