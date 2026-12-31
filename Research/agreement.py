"""Require three disjoint sets of veto connections to support the same intervention."""

import argparse
import hashlib
import zipfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import torch
from anticipate import capture, fingerprint, joined
from crossbook import advice
from focus import THRESHOLD, Selective, challenge, count, localized
from observations import parent_refs
from preview import packed, score, unpacked
from study import SEEDS, file_hash, freeze, init_cpu, predict, read, restore, store
from unseen import BASE, SOURCES, documents

ABC = "129bb6001beb828049a90a59b7dd3c2f0594a47012e48fc5177dfae38e658565"


class Agreement(Selective):
    def __init__(self, classes):
        super().__init__(classes)
        self.extra = torch.nn.ModuleList(
            torch.nn.Linear(self.veto.in_features, len(classes)) for _ in range(2)
        )

    def forward(self, x):
        a, g, h = self.signals(x)
        b = a + torch.relu(g - torch.relu(self.confirm(h)))
        v = self.veto(h)
        votes = torch.stack([layer(h) for layer in (self.brake, *self.extra)])
        v[:, self.classes] += torch.relu(votes.amin(0))
        return b + torch.relu(advice(self.reader(x)) - torch.relu(v))


def make_model(parent, classes, patches):
    net = Agreement(classes)
    net.load_state_dict(parent.state_dict(), strict=False)
    for layer, patch in zip((net.brake, *net.extra), patches, strict=True):
        layer.weight.copy_(unpacked(net.veto.weight.shape, patch)[classes])
        layer.bias.fill_(-THRESHOLD)
    return net.eval()


@torch.no_grad()
def plan(folder, s):
    m = restore(folder, parent_refs(folder, s)[1])
    data = joined(folder, s)
    p = capture(m, data)
    control = capture(m, joined(folder, s, ["development"]))
    initial = read(folder / "forecast/selective.json")["records"][str(s)]
    weights = [unpacked(m.veto.weight.shape, initial["patch"])]
    for _ in range(2):
        classes, d = localized(p, data["y"], control, torch.stack(weights).ne(0).any(0))
        if classes != initial["classes"]:
            raise ValueError("Incompatible veto sets")
        weights.append(d)
    shift = torch.relu(torch.stack([p.project(t) for t in weights]).amin(0) - THRESHOLD)
    vote = p.forecast(shift)
    results = score(p, data["y"], vote)
    if results["missed"]:
        raise ValueError("Limited coverage")
    return {
        "classes": initial["classes"],
        "banks": [packed(w) for w in weights],
        "forecast": fingerprint(vote),
        "score": results,
    }


@torch.no_grad()
def build(folder, s, row):
    net = make_model(
        restore(folder, parent_refs(folder, s)[1]), row["classes"], row["banks"]
    )
    r = dict(
        freeze(folder, net, f"forecast/{s}/agreement"),
        kind="agreement",
        context=32,
        classes=row["classes"],
    )
    net = restore(folder, r)
    x = joined(folder, s)["x"]
    for n in (1, 31, 1024):
        if fingerprint(predict(net, x, n).argmax(1)) != row["forecast"]:
            raise ValueError("Known decision changed")
    return r


def news(folder, download):
    path = folder / "abc.zip"
    if download and not path.exists():
        with urlopen(BASE + path.name, timeout=90) as f:
            raw = f.read(10000000)
        if hashlib.sha256(raw).hexdigest() != ABC:
            raise ValueError("Invalid news corpus")
        with path.open("xb") as f:
            f.write(raw)
    if file_hash(path) != ABC:
        raise ValueError("News digest mismatch")
    table = bytes(min(k, 127) for k in range(256))
    rows = {}
    with zipfile.ZipFile(path) as z:
        for name in ["abc/rural.txt", "abc/science.txt"]:
            b = z.read(name).replace(b"\r\n", b"\n").translate(table)
            for j in np.linspace(0, len(b) - 33, 40000, dtype=int):
                rows.setdefault(b[j : j + 32], b[j : j + 33])
    for tag in ["inaugural", "gutenberg", *SOURCES, "movie_reviews"]:
        with zipfile.ZipFile(folder / (tag + ".zip")) as z:
            for name in z.namelist():
                if name.endswith(".txt"):
                    b = z.read(name).replace(b"\r\n", b"\n").translate(table)
                    for j in range(len(b) - 31):
                        rows.pop(b[j : j + 32], None)
    raw = torch.tensor([list(row) for row in rows.values()], dtype=torch.long)
    return raw[:, :32], raw[:, 32]


@torch.no_grad()
def evaluate(folder, tag, x, y, models, lock):
    path = folder / f"forecast/agree-{tag}.json"
    if path.exists():
        return
    z = predict(restore(folder, models["157"]).reader, x, 256)
    d = advice(z)
    forecasts = {}
    data = {}
    for s in SEEDS:
        net = restore(folder, models[str(s)])
        old = read(folder / "forecast/before.json")["plans"][str(s)]["edits"][0][
            "patch"
        ]
        delta = unpacked(net.veto.weight.shape, old)
        cache = []
        for i in range(0, len(x), 256):
            sl = slice(i, i + 256)
            a, g, h = net.signals(x[sl])
            b = a + torch.relu(g - torch.relu(net.confirm(h)))
            v = net.veto(h)

            def top(shift, initial=v, base=b, raw=d[sl]):
                return (base + torch.relu(raw - torch.relu(initial + shift))).argmax(1)

            raw = h @ delta.T
            votes = torch.stack(
                [torch.relu(layer(h)) for layer in (net.brake, *net.extra)]
            )
            single = torch.zeros_like(v)
            single[:, net.classes] = votes[0]
            joint = torch.zeros_like(v)
            joint[:, net.classes] = votes.amin(0)
            cache.append(
                torch.stack((b.argmax(1), top(0), top(raw), top(single), top(joint)))
            )
        left, prev, direct, single, new = torch.cat(cache, 1)
        if ((new != prev) & (single == prev)).any():
            raise ValueError("Agreement expanded a change")
        data[s] = (left, prev, direct, single, new)
        forecasts[s] = {
            "prediction": fingerprint(new),
            "previous": fingerprint(prev),
            "changed": int((prev != new).sum()),
        }
    pre = folder / f"forecast/agree-{tag}-pre.json"
    store(
        pre, {"models": file_hash(lock), "predictions": forecasts, "x": fingerprint(x)}
    )
    table = {}
    for s in SEEDS:
        left, prev, direct, single, new = data[s]
        if tag == "abc":
            check = predict(restore(folder, models[str(s)]), x, 256).argmax(1)
            if not torch.equal(new, check):
                raise ValueError("Full model mismatch")
        else:
            earlier = read(folder / f"forecast/focus-{tag}.json")["scores"][str(s)]
            if earlier["after"] != fingerprint(single):
                raise ValueError("Control mismatch")
        table[s] = {
            name: count(prev, choices, y)
            for name, choices in [
                ("direct", direct),
                ("single", single),
                ("joint", new),
            ]
        }
        table[s]["reader"] = count(left, new, y)
        table[s]["digest"] = fingerprint(new)
    store(path, {"pre": file_hash(pre), "scores": table})
    print(
        tag,
        len(y),
        {
            k: [
                sum(r[k][v] for r in table.values())
                for v in ("gained", "lost", "changed")
            ]
            for k in ("direct", "single", "joint", "reader")
        },
        flush=True,
    )


@torch.no_grad()
def run(folder, download):
    plans = folder / "forecast/agree-plans.json"
    if not plans.exists():
        store(
            plans,
            {"records": {s: plan(folder, s) for s in SEEDS}, "threshold": THRESHOLD},
        )
    records = read(plans)["records"]
    lock = folder / "forecast/agree-lock.json"
    if not lock.exists():
        models = {s: build(folder, s, records[str(s)]) for s in SEEDS}
        store(
            lock,
            {
                "models": models,
                "plans": file_hash(plans),
                "control": file_hash(folder / "forecast/selective-lock.json"),
                "fresh": ABC,
                "protocol": "40,000 evenly spaced contexts per file, excluding all previous and duplicate contexts",
            },
        )
    models = read(lock)["models"]
    print("Verified three independent supports", flush=True)
    x, y = news(folder, download)
    evaluate(folder, "abc", x, y, models, lock)
    x, y, _ = challenge(folder)
    evaluate(folder, "reviews", x, y, models, lock)
    for tag, x, y, _ in documents(folder, False):
        evaluate(folder, tag, x, y, models, lock)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--download", action="store_true")
    cfg = parser.parse_args()
    init_cpu()
    torch.set_num_threads(2)
    run(cfg.folder.resolve(), cfg.download)
