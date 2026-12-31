"""Fit a selective patch and separate its effect from the reader on a third frozen corpus."""

import hashlib
import zipfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import torch
from anticipate import capture, fingerprint, joined
from crossbook import ExtendedCheck, advice
from observations import parent_refs
from preview import packed, score, unpacked
from risk import advise, combine, features, grades, review, witness
from scipy.optimize import linprog
from study import SEEDS, file_hash, freeze, predict, read, restore, store
from unseen import BASE, SOURCES, documents

MOVIES = "a41211ae685019137410268134db6a1a14428c89b671eb83056151a878539008"
THRESHOLD = 2.0


class Selective(ExtendedCheck):
    """An extra rectified signal at each affected output, driven by the original hidden activations."""

    def __init__(self, classes):
        super().__init__()
        self.register_buffer("classes", torch.tensor(classes, dtype=torch.long))
        self.brake = torch.nn.Linear(self.veto.in_features, len(classes))

    def forward(self, x):
        a, g, h = self.signals(x)
        b = a + torch.relu(g - torch.relu(self.confirm(h)))
        v = self.veto(h)
        v[:, self.classes] += torch.relu(self.brake(h))
        return b + torch.relu(advice(self.reader(x)) - torch.relu(v))


def fetch(folder, download):
    path = folder / "movie_reviews.zip"
    if download and not path.exists():
        with urlopen(BASE + path.name, timeout=90) as f:
            body = f.read(8000000)
        if hashlib.sha256(body).hexdigest() != MOVIES:
            raise ValueError("Unexpected archive")
        with path.open("xb") as f:
            f.write(body)
    if file_hash(path) != MOVIES:
        raise ValueError("Review digest mismatch")
    return path


def challenge(folder):
    table = bytes(min(i, 127) for i in range(256))
    rows = {}
    with zipfile.ZipFile(fetch(folder, False)) as z:
        for name in sorted(z.namelist()):
            if not name.endswith(".txt"):
                continue
            raw = z.read(name).replace(b"\r\n", b"\n").translate(table)
            if len(raw) < 33:
                continue
            for offset in np.linspace(
                0, len(raw) - 33, min(48, len(raw) - 32), dtype=int
            ):
                w = raw[offset : offset + 33]
                rows.setdefault(w[:32], (name, w))
    for tag in ["gutenberg", "inaugural", *SOURCES]:
        with zipfile.ZipFile(folder / (tag + ".zip")) as z:
            for name in z.namelist():
                if name.endswith(".txt"):
                    b = z.read(name).replace(b"\r\n", b"\n").translate(table)
                    for j in range(len(b) - 31):
                        rows.pop(b[j : j + 32], None)
    data = torch.tensor([list(w) for _, w in rows.values()], dtype=torch.long)
    return data[:, :32], data[:, 32], len({name for name, _ in rows.values()})


def localized(p, y, extra, exclude=None):
    # Require no extra inhibition on demonstrated wins or on unlabelled development proposals.
    wrong = (p.left == y) & (p.forecast() != y)
    active = p.forecast() != p.left
    change = p.h.new_zeros((p.b.shape[1], p.h.shape[1]))
    classes = sorted(set(p.rival[wrong].tolist()))
    for k in classes:
        lost = wrong & (p.rival == k)
        safe = (p.rival == k) & active & ~wrong
        population = (extra.rival == k) & (extra.left != extra.forecast())
        support = (p.h[lost] > 1e-7).any(0)
        if exclude is not None:
            support &= ~exclude[k]
        affected = p.h[lost][:, support]
        control = torch.cat((p.h[safe][:, support], extra.h[population][:, support]))
        # No hidden row identifier or input token enters this optimization.
        a = torch.cat((-affected, control))
        rhs = torch.cat(
            (
                -p.boundary[lost] - 0.05 - THRESHOLD,
                control.new_full((len(control),), THRESHOLD - 0.01),
            )
        )
        cost = 1 + control.mean(0) if len(control) else torch.ones(int(support.sum()))
        result = linprog(
            cost.double().numpy(),
            A_ub=a.double().numpy(),
            b_ub=rhs.double().numpy(),
            bounds=(0, None),
            method="highs",
        )
        if not result.success:
            raise ValueError("No safe selective solution")
        change[k, support] = torch.tensor(result.x, dtype=change.dtype)
    return classes, change


def line(folder, s):
    prior = parent_refs(folder, s)[1]
    m = restore(folder, prior)
    r = joined(folder, s)
    p = capture(m, r)
    extra = capture(m, joined(folder, s, ["development"]))
    classes, delta = localized(p, r["y"], extra)
    pre = p.forecast(torch.relu(p.project(delta) - THRESHOLD))
    performance = score(p, r["y"], pre)
    if performance["missed"]:
        raise ValueError("Unsafe selective repair")
    return {
        "classes": classes,
        "patch": packed(delta),
        "parent": prior,
        "forecast": fingerprint(pre),
        "score": performance,
    }


@torch.no_grad()
def create(folder, s, record):
    m = restore(folder, record["parent"])
    classes = record["classes"]
    candidate = Selective(classes)
    candidate.load_state_dict(m.state_dict(), strict=False)
    candidate.brake.weight.copy_(
        unpacked(m.veto.weight.shape, record["patch"])[classes]
    )
    candidate.brake.bias.fill_(-THRESHOLD)
    ck = dict(
        freeze(folder, candidate, f"forecast/{s}/selective"),
        kind="selective",
        context=32,
        classes=classes,
    )
    checked = restore(folder, ck)
    r = joined(folder, s)
    for n in [1, 31, 1024]:
        if fingerprint(predict(checked, r["x"], n).argmax(1)) != record["forecast"]:
            raise ValueError("Replayed switch did not match forecast")
    return ck


def count(a, b, y):
    return {
        "n": len(y),
        "gained": int(((a != y) & (b == y)).sum()),
        "lost": int(((a == y) & (b != y)).sum()),
        "changed": int((a != b).sum()),
    }


@torch.no_grad()
def evaluate(folder, tag, x, y, docs, ck, lock):
    out = folder / f"forecast/focus-{tag}.json"
    if out.exists():
        return
    prior = read(folder / "forecast/before.json")["plans"]
    records = read(folder / "forecast/selective.json")["records"]
    original = restore(folder, prior[str(SEEDS[0])]["parent"])
    z = predict(original.reader, x, 256)
    d = advice(z)
    holder = {}
    forecasts = {}
    from preview import Slice

    aux = witness(folder)
    for s in SEEDS:
        m = restore(folder, prior[str(s)]["parent"])
        matrix = unpacked(m.veto.weight.shape, records[str(s)]["patch"])
        direct = unpacked(m.veto.weight.shape, prior[str(s)]["edits"][0]["patch"])
        left = []
        older = []
        raw = []
        new = []
        cells = []
        inds = []
        base = []
        for i in range(0, len(x), 256):
            sl = slice(i, i + 256)
            a, g, h = m.signals(x[sl])
            b = a + torch.relu(g - torch.relu(m.confirm(h)))
            v = m.veto(h)
            old = (b + torch.relu(d[sl] - torch.relu(v))).argmax(1)
            simple = (b + torch.relu(d[sl] - torch.relu(v + h @ direct.T))).argmax(1)
            choice = (
                b
                + torch.relu(
                    d[sl] - torch.relu(v + torch.relu(h @ matrix.T - THRESHOLD))
                )
            ).argmax(1)
            left.append(b.argmax(1))
            older.append(old)
            raw.append(simple)
            new.append(choice)
            diff = choice != left[-1]
            cells.append(h[diff])
            inds.append(i + diff.nonzero().flatten())
            base.append(b[diff])
        a, b, c, e = map(torch.cat, [left, older, raw, new])
        q = torch.cat(inds)
        p = Slice.capture(m.veto, torch.cat(cells), torch.cat(base), z[q])
        f, _ = features(p, x[q], aux)
        risk = advise(read(folder / "forecast/risk.json"), f)
        holder[s] = a, b, c, e, risk
        forecasts[s] = {
            "hash": fingerprint(e),
            "from_previous": int((b != e).sum()),
            "from_simple": int((c != e).sum()),
            "risk": hashlib.sha256(np.stack(list(risk.values())).tobytes()).hexdigest(),
        }
    pre = folder / f"forecast/focus-{tag}-pre.json"
    store(
        pre,
        {
            "lock": file_hash(lock),
            "predictions": forecasts,
            "inputs": fingerprint(x),
            "docs": docs,
        },
    )
    results = {}
    probs = []
    labels = []
    for s in SEEDS:
        a, b, c, e, risk = holder[s]
        # A full forward pass provides an independent validation of the new family on reviews.
        # Earlier documents also have a recorded full check of the simple edit.
        if tag == "reviews":
            after = predict(restore(folder, ck[str(s)]), x, 256).argmax(1)
            if not torch.equal(after, e):
                raise ValueError("Inconsistent review forecast")
        else:
            if (
                fingerprint(c)
                != read(folder / f"forecast/{tag}.json")["scores"][str(s)]["digest"]
            ):
                raise ValueError("Mismatched comparison")
        probs.append(risk)
        sel = e != a
        labels.append(grades(a[sel].numpy(), e[sel].numpy(), y[sel].numpy()))
        results[s] = {
            "primary": count(b, e, y),
            "simple": count(b, c, y),
            "reader": count(a, e, y),
            "after": fingerprint(e),
        }
        print(tag, s, results[s]["primary"], results[s]["simple"], flush=True)
    report = review(
        combine(probs),
        np.concatenate(labels),
        read(folder / "forecast/risk.json")["settings"],
    )
    store(out, {"pre": file_hash(pre), "scores": results, "review": report})


@torch.no_grad()
def run(folder):
    plans = folder / "forecast/selective.json"
    if not plans.exists():
        store(
            plans,
            {"records": {s: line(folder, s) for s in SEEDS}, "threshold": THRESHOLD},
        )
    records = read(plans)["records"]
    lock = folder / "forecast/selective-lock.json"
    if not lock.exists():
        ck = {s: create(folder, s, records[str(s)]) for s in SEEDS}
        store(
            lock,
            {
                "models": ck,
                "plan": file_hash(plans),
                "control": file_hash(folder / "forecast/confirmed.json"),
                "risk": file_hash(folder / "forecast/risk.json"),
                "fresh": MOVIES,
                "protocol": "48 uniformly spaced windows per film review. Exclude prior contexts and repeated contexts. Other two corpora now exploratory.",
            },
        )
    ck = read(lock)["models"]
    print("Selective models verified", flush=True)
    x, y, n = challenge(folder)
    evaluate(folder, "reviews", x, y, n, ck, lock)
    for tag, x, y, parts in documents(folder, False):
        evaluate(folder, tag, x, y, len(parts), ck, lock)


if __name__ == "__main__":
    import argparse

    from study import init_cpu

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--download", action="store_true")
    cfg = parser.parse_args()
    init_cpu()
    fetch(cfg.folder, cfg.download)
    run(cfg.folder.resolve())
