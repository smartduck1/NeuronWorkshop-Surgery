"""Explain a frozen direct classifier edit without training or saving any model.

Scores on the two endpoints are ONNX Runtime measurements. Intermediate
predictions and single-coordinate reversals are analytic estimates on fixed
features. They cannot be used to promote an edit without fresh evidence.
"""

from pathlib import Path
from collections import Counter
import argparse
import json

import numpy as np

import wsp_guardedit as edit
from vision_inputs import check, digest, read, sha
from wsp_history import publish, write


def state(y, b, a):
    if b == y:
        return "lost" if a != b else "kept"
    return "fixed" if a == y else "other" if a != b else "missed"


def leave_one(z, features, dw, y):
    """Vectorized exact score arithmetic for removing each scalar in isolation.

    Compare the affected class to the highest unaffected competitor. Never
    allocate a cases x weights x classes cube or serialize model variants.
    """
    check(
        z.ndim == 2
        and features.ndim == 2
        and dw.shape == (z.shape[1], features.shape[1])
        and len(features) == len(z) == len(y)
        and z.shape[1] >= 2
        and len(z) > 0,
        "ablation shape mismatch",
    )
    check(all(np.isfinite(a).all() for a in (z, features, dw)), "non-finite input")
    choices = z.argmax(1)
    correct = choices == y
    out = []
    for row in range(dw.shape[0]):
        if not np.any(dw[row]):
            continue
        other = z.copy()
        other[:, row] = -np.inf
        rival = other.argmax(1)
        limit = other[np.arange(len(z)), rival]
        for col in np.flatnonzero(dw[row]):
            score = z[:, row] - dw[row, col] * features[:, col]
            winner = np.where(
                (score > limit) | ((score == limit) & (row < rival)), row, rival
            )
            changed = choices != winner
            goes = winner == y
            uncertainty = np.abs(score - limit) <= 2.0e-5 * (1 + np.abs(limit))
            out.append(
                dict(
                    row=int(row),
                    col=int(col),
                    delta=float(dw[row, col]),
                    changed=int(changed.sum()),
                    would_lose=int(np.sum(correct & ~goes)),
                    would_fix=int(np.sum(~correct & goes)),
                    near_ties=int(uncertainty.sum()),
                )
            )
    return out


def details(z, b, f, delta, bank, ridx):
    """Decompose the final winner versus the old winner, with signs."""
    before = z.argmax(1)
    after = b.argmax(1)
    shift = f @ delta.T
    check(
        np.allclose(z + shift, b, rtol=3.0e-4, atol=4.0e-4),
        "final classifier replay mismatch",
    )
    lo, hi = edit.intervals(z, shift, bank.y)
    out = []
    for i in ridx:
        old = int(before[i])
        new = int(after[i])
        target = int(bank.y[i])
        check(old != new, "need a changed winner")
        # Only these two rows contribute to the final pair's score difference.
        terms = np.concatenate((f[i] * delta[new], -f[i] * delta[old]))
        order = np.argsort(-np.abs(terms), kind="stable")
        contributors = []
        width = delta.shape[1]
        for j in order[:8]:
            if terms[j] == 0:
                continue
            r = new if j < width else old
            k = int(j % width)
            contributors.append(
                dict(row=r, col=k, delta=float(delta[r, k]), effect=float(terms[j]))
            )
        gap0 = float(z[i, new] - z[i, old])
        gap1 = float(b[i, new] - b[i, old])
        entry = edit.intervals(z[i : i + 1], shift[i : i + 1], np.array([new]))[0][0]
        leave = edit.intervals(z[i : i + 1], shift[i : i + 1], np.array([old]))[1][0]
        supported = bool(
            entry <= 1 and leave >= 0 and (z[i] + shift[i]).argmax() == new
        )
        out.append(
            dict(
                id=sha((bank.file_sha + bank.ids[i]).encode())[:14],
                slice=bank.slices[i],
                status=state(target, old, new),
                truth=target,
                old=old,
                new=new,
                from_margin=gap0,
                to_margin=gap1,
                estimated_entry=float(entry) if supported else None,
                estimated_exit=float(leave) if supported else None,
                truth_range=[float(lo[i]), float(hi[i])] if lo[i] < hi[i] else None,
                initial=z[i].tolist(),
                slope=shift[i].tolist(),
                measured=b[i].tolist(),
                residual=float(gap1 - gap0 - terms.sum()),
                terms=contributors,
            )
        )
    return out


def describe(parent, run, data, source, names=None, expected=None, max_work=100000000):
    lock, raw, changed, ratio = edit.replay(run, parent, expected)
    if source in ("train", "guard"):
        h = lock[source]
    else:
        check(
            source.startswith("blind")
            and source[5:].isdigit()
            and int(source[5:]) < len(lock["blind"]),
            "source must be train, guard or blind0, blind1 and so on",
        )
        h = lock["blind"][int(source[5:])]
    check(digest(data) == h, "source mismatch")
    _, w, _ = edit.validated(raw)
    _, k, _ = edit.validated(changed)
    bank = edit.load_bank(data, len(w))
    check(bank.file_sha == h, "source changed during read")
    if source.startswith("blind"):
        for previous in read(run / "separation.json"):
            edit.no_overlap(previous, bank.keys())
    if names is None:
        names = [str(i) for i in range(len(w))]
    check(
        len(names) == len(w)
        and len(set(names)) == len(w)
        and all(isinstance(x, str) and x.strip() for x in names),
        "one distinct display name per class",
    )
    z = edit.infer(raw, bank.x, lock["threads"])
    _, features = edit.infer(raw, bank.x, lock["threads"], True)
    b = edit.infer(changed, bank.x, lock["threads"])
    delta = k.astype("d") - w
    ids = np.flatnonzero(z.argmax(1) != b.argmax(1))
    rows = details(z, b, features, delta, bank, ids)
    rows.sort(key=lambda r: (("lost", "fixed", "other").index(r["status"]), r["id"]))
    check(len({r["id"] for r in rows}) == len(rows), "pseudonym collision")
    summary = edit.transitions(z, b, bank.y)
    entries = int(np.count_nonzero(delta))
    # Limit CPU work explicitly and mark unavailable estimates as missing.
    ablations = (
        leave_one(b, features, delta, bank.y) if entries * len(z) <= max_work else None
    )
    roles = dict(Counter(r["status"] for r in rows))
    check(
        roles.get("fixed", 0) == summary["fixed"]
        and roles.get("lost", 0) == summary["lost"]
        and roles.get("other", 0) == summary["wrong_to_other"],
        "bad case accounting",
    )
    return dict(
        source=source,
        classes=names,
        tensor=lock["tensor"],
        weight_shape=list(w.shape),
        relative_norm=ratio,
        weights=entries,
        lock=digest(run / "lock.json"),
        model=sha(changed),
        parent=sha(raw),
        data=bank.file_sha,
        summary=summary,
        rows=rows,
        ablations=ablations,
        notes="Only endpoint decisions are measured. Slider and single-weight reversals are estimates. No models are written.",
    )


def render(data, dest):
    check(
        len(data) > 0 and all(isinstance(k, str) and k.strip() for k in data),
        "no titled report",
    )
    template = Path(__file__).with_name("margin_template.html").read_text("utf8")
    check(template.count("@@REPORT@@") == 1, "report template")
    payload = json.dumps(
        data, ensure_ascii=True, allow_nan=False, separators=(",", ":")
    ).replace("<", r"\u003c")
    publish(dest, template.replace("@@REPORT@@", payload).encode("utf8"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("dest", type=Path, help="new folder")
    p.add_argument("--source", default="guard")
    p.add_argument("--title", default="Direct edit")
    p.add_argument("--classes", nargs="+")
    p.add_argument("--lock", help="pinned SHA-256 from fit")
    a = p.parse_args()
    report = describe(a.parent, a.folder, a.data, a.source, a.classes, a.lock)
    a.dest.mkdir(parents=True, exist_ok=False)
    write(a.dest / "impact.json", report)
    render({a.title: report}, a.dest / "index.html")
    print(report["summary"], "edited weights", report["weights"])


if __name__ == "__main__":
    main()
