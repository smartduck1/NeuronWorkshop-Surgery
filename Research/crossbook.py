"""Train on next characters in disjoint text. Test extra high-confidence suggestions with a learned veto."""

from __future__ import annotations

import torch
from counterpath import KNOWN, Checked, panel, solve_limits, tally
from repairs import windows
from study import (
    PAIR,
    SEEDS,
    corpus,
    file_hash,
    freeze,
    predict,
    read,
    restore,
    setup,
    store,
)
from torch import nn
from torch.nn import functional as F

RESERVED = ("austen-emma", "shakespeare-macbeth")
STEPS = 2400


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.tokens = nn.Embedding(128, 32)
        self.rnn = nn.GRU(32, 128, batch_first=True)
        self.readout = nn.Linear(128, 128)

    def stream(self, x):
        return self.readout(self.rnn(self.tokens(x))[0])

    def forward(self, x):
        return self.stream(x)[:, -1]


def teach(folder):
    torch.manual_seed(601411)
    model = Reader()
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    train = [
        z[key][:, 0].contiguous()
        for pair in KNOWN
        for z in [corpus(folder, pair=pair)]
        for key in ("old", "new")
    ]
    logs = []
    for i in range(STEPS):
        if i in (1700, 2200):
            opt.param_groups[0]["lr"] *= 0.45
        windows = [z.unfold(0, 33, 1)[torch.randint(len(z) - 32, (8,))] for z in train]
        batch = torch.cat(windows)
        logits = model.stream(batch[:, :-1])
        loss = F.cross_entropy(logits[:, 8:].reshape(-1, 128), batch[:, 9:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (i + 1) % 400 == 0:
            logs.append([i + 1, float(loss.detach())])
            print("predictor", logs[-1], flush=True)
    return {
        "steps": STEPS,
        "pairs": KNOWN,
        "loss": logs,
        "checkpoint": dict(
            freeze(folder, model, "selfrepair/reader"), kind="reader", context=32
        ),
    }


def advice(z):
    # Only high-confidence next symbols have a nonzero channel.
    p = z.softmax(-1).clamp(max=1 - 1e-6)
    return 2 * F.relu(torch.logit(p, eps=1e-6) - 1.5)


class ExtendedCheck(Checked):
    def __init__(self):
        super().__init__("inhibit")
        self.reader = Reader()
        self.veto = nn.Linear(self.confirm.in_features, 128)

    def forward(self, x):
        parent, boost, second = self.signals(x)
        guarded = parent + F.relu(boost - F.relu(self.confirm(second)))
        return guarded + F.relu(advice(self.reader(x)) - F.relu(self.veto(second)))


def extra(folder, pair, reader):
    x, y = windows(folder, pair, 32)
    z = predict(reader, x, 256)
    return x, y, advice(z), z


@torch.no_grad()
def fit(folder, s, model, panels):
    record = read(folder / "selfrepair/last-lock.json")["models"][str(s)]["inhibit"]
    base = restore(folder, record)
    new = ExtendedCheck()
    for key in ("a", "b", "embed", "confirm", "c"):
        getattr(new, key).load_state_dict(getattr(base, key).state_dict())
    new.reader.load_state_dict(model.state_dict())
    cal, _ = windows(folder, PAIR, 32, "calibration")

    def features(x):
        return torch.cat([new.signals(chunk)[2] for chunk in x.split(1024)])

    mu = features(cal).double().mean(0).numpy()
    rows = []
    for x, y, d, _ in panels:
        b = predict(base, x)
        mask = (b.argmax(1) == y) | ((b + d).argmax(1) == y)
        rows.append([features(x[mask]), b[mask], d[mask], y[mask]])
    h, b, d, y = [torch.cat(arr) for arr in zip(*rows, strict=True)]
    w, bias, stats = solve_limits(
        h.numpy(), b.numpy(), d.numpy(), y.numpy(), mu, inhibit=True
    )
    new.veto.weight.copy_(torch.from_numpy(w))
    new.veto.bias.copy_(torch.from_numpy(bias))
    ck = dict(
        freeze(folder, new, f"selfrepair/{s}/transfer"), kind="transfer", context=32
    )
    frozen = restore(folder, ck)
    checks = []
    for x, y, d, _ in panels:
        b = predict(base, x)
        after = predict(frozen, x, 256)
        counts = tally(b, b + d, after, y)
        if counts["missed"] or not torch.isfinite(after).all():
            raise ValueError("Veto failed to preserve known correct answers")
        protected = after.argmax(1) == y
        if not torch.equal(predict(frozen, x[protected], 31).argmax(1), y[protected]):
            raise ValueError("Batch-sensitive prediction")
        checks.append(counts)
    print("protected +", s, sum(r["wins"] for r in checks), flush=True)
    return {"checkpoint": ck, "stats": stats, "known": checks}


@torch.no_grad()
def assess(folder, reader, models):
    x, y, d, z = extra(folder, RESERVED, reader)
    scores = {}
    for s, ck in models.items():
        old = restore(
            folder,
            read(folder / "selfrepair/last-lock.json")["models"][str(s)]["inhibit"],
        )
        native, inc = panel(old, x)
        guard = predict(old, x)
        updated = predict(restore(folder, ck), x, 256)
        scores[s] = {
            k: tally(native, native + inc, v, y)
            for k, v in [
                ("retained", guard),
                ("unrestricted", guard + d),
                ("transfer", updated),
                ("reader", z),
            ]
        }
        scores[s]["vs_guard"] = tally(guard, guard, updated, y)
    return scores


def run(folder):
    p = folder / "selfrepair/reader.json"
    if not p.exists():
        store(p, teach(folder))
    reader = restore(folder, read(p)["checkpoint"])
    panels = [extra(folder, pair, reader) for pair in KNOWN]
    models = {}
    for s in SEEDS:
        p = folder / f"selfrepair/{s}/transfer.json"
        if not p.exists():
            store(p, fit(folder, s, reader, panels))
        models[s] = read(p)["checkpoint"]
    cfg = folder / "selfrepair/transfer-lock.json"
    store(
        cfg,
        {
            "models": models,
            "pair": RESERVED,
            "training": KNOWN,
            "primary": "transfer",
            "threshold": 1.5,
            "multiplier": 2.0,
        },
    )
    scores = assess(folder, reader, models)
    store(
        folder / "selfrepair/transfer.json", {"lock": file_hash(cfg), "scores": scores}
    )
    for name in next(iter(scores.values())):
        print(
            name,
            [
                sum(q[name][k] for q in scores.values())
                for k in (
                    "old_wins",
                    "old_losses",
                    "wins",
                    "losses",
                    "wins_retained",
                    "recovered",
                )
            ],
        )


if __name__ == "__main__":
    run(setup(__doc__))
