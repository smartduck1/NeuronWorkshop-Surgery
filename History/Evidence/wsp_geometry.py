"""Measure effective LoRA changes without expanding a dense layer. Include runtime scales and inactive paths."""

import argparse
import math
import re
from pathlib import Path

import numpy as np

from wsp_deck import write
from wsp_history import History
from wsp_splice import Parent, qwen
from wsp_verdict import deck_data, require


def array(obj, k):
    dtype, shape = obj.spec[k]
    if dtype == "BF16":
        x = np.frombuffer(obj.tensor(k), "<u2")
        return (x.astype("<u4") << 16).view("<f4").astype("float64").reshape(shape)
    return (
        np.frombuffer(obj.tensor(k), "<f4" if dtype == "F32" else "<f2")
        .astype("float64")
        .reshape(shape)
    )


def geometry(a, b, c, d):
    """Compare B A to D C via two thin QR factorizations, including non-square or different ranks."""
    a, b, c, d = [np.asarray(x, dtype=np.float64) for x in (a, b, c, d)]
    require(
        all(x.ndim == 2 and x.size and np.isfinite(x).all() for x in (a, b, c, d)),
        "invalid low-rank layer",
    )
    require(
        b.shape[1] == a.shape[0]
        and d.shape[1] == c.shape[0]
        and b.shape[0] == d.shape[0]
        and a.shape[1] == c.shape[1],
        "incompatible factors",
    )
    rank = a.shape[0]
    l = np.linalg.qr(np.hstack([b, d]), mode="r")
    r = np.linalg.qr(np.hstack([a.T, c.T]), mode="r")
    base = l[:, :rank] @ r[:, :rank].T
    other = l[:, rank:] @ r[:, rank:].T
    x = float(np.linalg.norm(base))
    y = float(np.linalg.norm(other))
    s = np.linalg.svd(other - base, compute_uv=False)
    delta = float(np.linalg.norm(s))
    tiny = max(x, y) * 1e-12
    zero = delta <= tiny
    e = np.cumsum(s * s)
    return dict(
        base=x,
        other=y,
        delta=delta,
        relative=delta / x if x else None,
        cosine=float(np.clip(np.sum(base * other) / (x * y), -1, 1)) if x and y else None,
        operator_norm=float(s[0]),
        effective_zero=zero,
        rank_95=0 if zero else int(np.searchsorted(e, 0.95 * e[-1])) + 1,
        stable_rank=0 if zero else float(e[-1] / s[0] ** 2),
    )


def measure(left, right):
    rows = []
    for name in sorted(left.spec):
        if name.endswith("_a.weight") and not name.startswith("mixers."):
            companion = name[:-9] + "_b.weight"
        elif name.endswith(".lora_A"):
            companion = name[:-1] + "B"
        else:
            continue
        require(
            name in right.spec and companion in left.spec and companion in right.spec,
            "missing pair " + name,
        )
        if name.startswith("core_lora."):
            group = "core" if name.startswith("core_lora.pass_1.") else "dormant"
        elif name.startswith("coda_lora."):
            group = "coda" if ".universal." in name else "dormant"
        else:
            group = "ink"
        if group == "dormant":
            continue

        def scale(model):
            if group == "ink":
                return 1.0
            if group == "core":
                return 0.25
            layer = int(name.split(".")[2])
            return float(0.25 * np.clip(array(model, "meta.cd_omega")[layer - 28], 0, 1))

        s0, s1 = scale(left), scale(right)
        if (
            s0 == s1
            and left.tensor(name) == right.tensor(name)
            and left.tensor(companion) == right.tensor(companion)
        ):
            continue
        row = geometry(
            array(left, name),
            s0 * array(left, companion),
            array(right, name),
            s1 * array(right, companion),
        )
        rows.append(dict(layer=name, group=group, scale_before=s0, scale_after=s1, **row))
    totals = {}
    for group in sorted({r["group"] for r in rows}):
        rr = [r for r in rows if r["group"] == group]
        totals[group] = dict(
            changed=len(rr),
            equivalent=sum(r["effective_zero"] for r in rr),
            combined_norm=math.sqrt(sum(r["delta"] ** 2 for r in rr)),
            top=max(rr, key=lambda r: r["delta"])["layer"],
        )
    gates = []
    for k in sorted(left.spec):
        if re.fullmatch(r"mixers\.\d+\.gate\.weight", k):

            def transformed(model):
                return 1 / (1 + np.exp(-np.clip(array(model, k), -700, 700)))

            change = transformed(right) - transformed(left)
            gates.append(
                dict(
                    layer=k,
                    mean_abs=float(np.mean(np.abs(change))),
                    max_abs=float(np.max(np.abs(change))),
                )
            )
    return dict(totals=totals, changed=sorted(rows, key=lambda r: -r["delta"]), gates=gates)


def audit(pool, models, deck):
    _, ref, _ = deck_data(deck)
    h = History(pool / "inkpool")
    ink = []
    for a in ("i0", "i3"):
        name, value = next(iter(ref[a]["weights"].items()))
        model = Parent(h.model(Path(name).stem))
        require(model.sha == value, "unregistered checkpoint")
        ink.append(model)
    q = qwen(pool, models, deck)
    return dict(
        i=measure(*ink),
        q=measure(q.a, q.b),
        scope="Only linear low-rank operators. Qwen uses pass 1 of the extra core, post-think universal coda, 0.25 LoRA scale and clamped omega. Gates shown separately after sigmoid. Inkling uses stored pairs at unit scale. Neither activation frequencies nor accuracy follow from these norms.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pool", type=Path)
    p.add_argument("models", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--deck", type=Path, default=Path("deck"))
    a = p.parse_args()
    result = audit(a.pool, a.models, a.deck)
    write(a.out, result)
    for f in "iq":
        print(f, result[f]["totals"])
