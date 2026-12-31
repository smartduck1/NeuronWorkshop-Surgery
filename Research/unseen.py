"""Seal numerical and probabilistic forecasts on new documents, then reveal actual continuations."""

import argparse
import hashlib
import zipfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import torch
from anticipate import fingerprint
from counterpath import tally
from crossbook import advice
from observations import parent_refs
from preview import Slice, unpacked
from risk import advise, combine, features, grades, review, witness
from speechtest import getfile
from study import (
    PAIR,
    SEEDS,
    corpus,
    file_hash,
    init_cpu,
    predict,
    read,
    restore,
    store,
)

BASE = "https://raw.githubusercontent.com/nltk/nltk_data/550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/packages/corpora/"
SOURCES = {
    "state_union": (
        "366c1dc82b2abf896f42b2ec50ba802a0141a29f75d29ca48a7a243ce5bfbe8d",
        1024,
    ),
    "webtext": (
        "9e32dbae4879464b8f420a0dc721855bb26167b720d7695588d2ca2aeadf501a",
        12288,
    ),
}


def documents(folder, download):
    raw = {}
    table = bytes(min(i, 127) for i in range(256))

    def clean(b):
        return b.replace(b"\r\n", b"\n").translate(table)

    for tag, (digest, take) in SOURCES.items():
        file = folder / (tag + ".zip")
        if not file.exists() and download:
            with urlopen(BASE + tag + ".zip", timeout=90) as f:
                z = f.read(8000000)
            if hashlib.sha256(z).hexdigest() != digest:
                raise ValueError("Wrong corpus")
            with file.open("xb") as f:
                f.write(z)
        if file_hash(file) != digest:
            raise ValueError("Untrusted text")
        raw[tag] = {}
        with zipfile.ZipFile(file) as z:
            for name in sorted(z.namelist()):
                if name.endswith(".txt"):
                    b = clean(z.read(name))
                    raw[tag][Path(name).stem] = [
                        b[j : j + 33] for j in range(min(take, len(b) - 32))
                    ]
    candidates = {
        row[:32] for group in raw.values() for data in group.values() for row in data
    }
    corpus(folder, pair=PAIR)
    for path in [folder / "gutenberg.zip", getfile(folder, False)]:
        with zipfile.ZipFile(path) as z:
            for name in z.namelist():
                if not name.endswith(".txt"):
                    continue
                b = clean(z.read(name))
                candidates.difference_update(b[j : j + 32] for j in range(len(b) - 31))
    for tag, files in raw.items():
        keep = []
        parts = []
        for name, rows in files.items():
            start = len(keep)
            for v in rows:
                if v[:32] in candidates:
                    candidates.remove(v[:32])
                    keep.append(list(v))
            parts.append([name, len(keep) - start, len(rows)])
        data = torch.tensor(keep, dtype=torch.long)
        yield tag, data[:, :32], data[:, 32], parts


@torch.no_grad()
def forecast(folder, tag, x, lock):
    # This function has no target argument. No forward call to the updated model until scoring.
    rules = read(folder / "forecast/risk.json")
    plans = read(folder / "forecast/before.json")["plans"]
    aux = witness(folder)
    reader = restore(folder, parent_refs(folder, SEEDS[0])[1]).reader
    z = predict(reader, x, 256)
    d = advice(z)
    r = z.argmax(1)
    ids = torch.arange(len(x))
    state = {}
    manifest = {}
    for s in SEEDS:
        m = restore(folder, plans[str(s)]["parent"])
        scores = []
        cells = []
        indices = []
        before = []
        for off in range(0, len(x), 256):
            sl = slice(off, off + 256)
            a, g, h = m.signals(x[sl])
            b = a + torch.relu(g - torch.relu(m.confirm(h)))
            scores.append(b)
            before.append((b + torch.relu(d[sl] - torch.relu(m.veto(h)))).argmax(1))
            ri = r[sl]
            j = torch.arange(len(ri))
            active = (
                (ri != b.argmax(1))
                & (d[sl][j, ri] > 0)
                & (b[j, ri] + d[sl][j, ri] >= b.max(1).values - 1e-4)
            )
            cells.append(h[active])
            indices.append(ids[sl][active])
        q = torch.cat(indices)
        b = torch.cat(scores)
        old = torch.cat(before)
        p = Slice.capture(m.veto, torch.cat(cells), b[q], z[q])
        delta = unpacked(m.veto.weight.shape, plans[str(s)]["edits"][0]["patch"])
        choice = p.forecast(p.project(delta))
        out = b.argmax(1)
        out[q] = choice
        if not torch.equal(p.forecast(), old[q]):
            raise ValueError("Baseline drift")
        f, _ = features(p, x[q], aux)
        changed = choice != p.left
        # Predict risk of enabling a particular proposed output. Also score the sparse edit itself.
        prob = advise(rules, f)
        alarms = {k: v[changed.numpy()] for k, v in prob.items()}
        changeout = out != old
        if not torch.equal(out[changeout], b.argmax(1)[changeout]):
            raise ValueError("Unexpected edit direction")
        switched = (choice != p.forecast()).numpy()
        expected_drops = float(prob["gain"][switched].sum())
        expected_gains = float(prob["joint"][switched].sum())
        manifest[s] = {
            "forecast": fingerprint(out),
            "active": len(q),
            "candidates": int(changed.sum()),
            "edit_changes": int(changeout.sum()),
            "estimated_drops": expected_drops,
            "estimated_gains": expected_gains,
            "probability_sha": hashlib.sha256(
                np.stack(list(alarms.values())).tobytes()
            ).hexdigest(),
            "expected_losses": float(alarms["joint"].sum()),
        }
        state[s] = (b, old, out, alarms)
    pre = folder / f"forecast/{tag}-pre.json"
    store(pre, {"protocol": file_hash(lock), "x": fingerprint(x), "forecast": manifest})
    return state, pre


@torch.no_grad()
def score(folder, tag, x, y, parts, state, pre):
    confirmed = read(folder / "forecast/confirmed.json")["records"]
    rules = read(folder / "forecast/risk.json")
    scores = {}
    alarms = []
    grades_all = []
    for s in SEEDS:
        b, old, out, prob = state[s]
        new = restore(folder, confirmed[str(s)]["checkpoint"])
        after = predict(new, x, 256)
        a = after.argmax(1)
        if not torch.equal(a, out):
            raise ValueError("Forecast disagreed on unseen inputs")
        left = b.argmax(1)
        edited = left != a
        alarms.append(prob)
        target = grades(left[edited].numpy(), a[edited].numpy(), y[edited].numpy())
        grades_all.append(target)
        direct = {
            "wins": int(((old != y) & (a == y)).sum()),
            "losses": int(((old == y) & (a != y)).sum()),
            "changed": int((old != a).sum()),
        }
        row = tally(b, b, after, y)
        offset = 0
        sub = {}
        for name, n, _ in parts:
            sl = slice(offset, offset + n)
            sub[name] = {
                "n": n,
                "wins": int(((left[sl] != y[sl]) & (a[sl] == y[sl])).sum()),
                "losses": int(((left[sl] == y[sl]) & (a[sl] != y[sl])).sum()),
            }
            offset += n
        scores[s] = {
            "post": row,
            "vs_previous": direct,
            "digest": fingerprint(a),
            "documents": sub,
        }
        print(tag, s, "full check", row["wins"], row["losses"], direct, flush=True)
    report = review(combine(alarms), np.concatenate(grades_all), rules["settings"])
    print(tag, report, flush=True)
    store(
        folder / f"forecast/{tag}.json",
        {"lock": file_hash(pre), "parts": parts, "scores": scores, "review": report},
    )


def run(folder, download=False):
    lock = folder / "forecast/holdout.json"
    store(
        lock,
        {
            "links": {
                k: file_hash(folder / "forecast" / (k + ".json"))
                for k in ["risk", "before", "confirmed"]
            },
            "panels": SOURCES,
            "protocol": "Each document from the start. Strip CRLF pairs to LF, clamp at 127. Exclude exact 32-byte contexts in both old corpora and duplicates across the new sets. Score top 5% ranked by parent-loss risk among switches. No model selection on either set.",
        },
    )
    cases = []
    for tag, x, y, parts in documents(folder, download):
        if not (folder / f"forecast/{tag}.json").exists():
            print("Predicting", tag, len(x), flush=True)
            state, pre = forecast(folder, tag, x, lock)
            cases.append((tag, x, y, parts, state, pre))
    for args in cases:
        score(folder, *args)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--download", action="store_true")
    args = ap.parse_args()
    init_cpu()
    run(args.folder.resolve(), args.download)
