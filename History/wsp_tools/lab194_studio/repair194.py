"""Keep complementary wins by fitting a constrained correction to the existing final transport matrix."""

from base194 import *
import numpy as np, torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from safetensors import safe_open


def features(panel, path):
    with safe_open(path, framework="pt") as a:
        meta = a.metadata()
        need(
            meta["panel"] == sha(panel)
            and meta["model"] == read(MODEL / "experiment.json")["model"]
            and meta["plan"] == PLAN,
            "mismatched panel",
        )
    return load_file(path), torch.tensor(np.load(panel)["label"], dtype=torch.long)


def design(f, w, blend):
    x = F.normalize(f["h55"] - w["h55.center"])
    readout = f["answer"].clone()
    for k, g in blend.items():
        readout += g * (f[k] @ w["write"])
    return x, readout


def protect(x, score, y, keep, margin=6.0):
    # Project the shared linear edit onto the active class-margin constraints.
    # Each step is a minimum-length update along the current violating row.
    need(
        x.ndim == score.ndim == 2
        and len(x) == len(score) == len(y)
        and y.shape == keep.shape == (len(x),)
        and keep.dtype == torch.bool
        and keep.any(),
        "invalid constraints",
    )
    need(
        score.shape[1] >= 2
        and y.dtype == torch.long
        and y.min() >= 0
        and y.max() < score.shape[1],
        "invalid classes",
    )
    need(
        torch.isfinite(x).all() and torch.isfinite(score).all() and margin > 0,
        "invalid scores",
    )
    y = y[keep]
    x = x[keep].double()
    score = score[keep].double()
    need((x.norm(dim=1) > 1.0e-9).all(), "zero feature cannot be moved")
    step = torch.zeros(
        (x.shape[1], score.shape[1]), dtype=torch.float64, device=x.device
    )
    target = F.one_hot(y, score.shape[1]).bool()
    initial = score.gather(1, y[:, None]) - score.masked_fill(target, -torch.inf).amax(
        1, keepdim=True
    )
    # Correct existing losses. Correct but close cases get a smaller safety margin.
    goal = torch.where(
        initial <= 0, margin, (initial * 0.5).clamp(0.8, margin)
    ).flatten()
    trace = []
    for it in range(60):
        z = score + x @ step
        bad = z.masked_fill(target, -torch.inf).argmax(1)
        diff = goal - (z.gather(1, y[:, None]) - z.gather(1, bad[:, None])).flatten()
        ids = torch.where(diff > 1.0e-4)[0]
        trace.append(int(len(ids)))
        if not len(ids):
            break
        for i in ids[diff[ids].argsort(descending=True)]:
            v = x[i]
            s = score[i] + v @ step
            j = int(s.masked_fill(target[i], -torch.inf).argmax())
            amt = float(goal[i] - s[y[i]] + s[j])
            if amt > 0:
                update = v * (0.52 * amt / float(v @ v))
                step[:, y[i]] += update
                step[:, j] -= update
    need(torch.isfinite(step).all(), "bad correction")
    return step.float(), trace


def summary(p, y, base):
    ok = p == y
    b = base == y
    return dict(
        correct=int(ok.sum()),
        wins=torch.where(ok & ~b)[0].tolist(),
        losses=torch.where(~ok & b)[0].tolist(),
        pred=p.tolist(),
    )


def apply(f, w, word, blend, update):
    x, a = design(f, w, blend)
    return F.normalize(a + (x @ update) @ w["write"]) @ word.T


def fit(out):
    out.mkdir()
    f, y = features(PRE / "prospect/replica.npz", LAB / "known.safetensors")
    old = read(PRE / "prospect/result.json")
    a = f["z2"].argmax(1)
    b = f["z3"].argmax(1)
    need(
        a.tolist() == old["measured"]["two"] and b.tolist() == old["measured"]["three"],
        "baseline drift",
    )
    w = load_file(PRE / "deep/native.safetensors")
    word = load_file(LAB / "concepts.safetensors")["word"]
    win = torch.tensor(old["wins"])
    loss = torch.tensor(old["losses"])
    keep = (a == y) | (b == y)
    opts = [
        {},
        {"eye": 0.65},
        {"p21": 0.4, "eye": 0.65},
        {"eye": 0.85, "p23": 0.45, "h33": 0.18},
        {"eye": 1.0, "p21": 0.65, "p23": 0.42},
    ]
    runs = []
    changes = []
    for blend in opts:
        x, readout = design(f, w, blend)
        score = readout @ word.T
        step, trace = protect(x, score, y, keep)
        update = (
            torch.linalg.solve((w["write"] @ word.T).double().T, step.double().T)
            .T.float()
            .contiguous()
        )
        z = apply(f, w, word, blend, update)
        row = summary(z.argmax(1), y, b)
        row.update(
            blend=blend,
            unrepaired=summary(score.argmax(1), y, b),
            kept=int((z[win].argmax(1) == y[win]).sum()),
            restored=int((z[loss].argmax(1) == y[loss]).sum()),
            active=trace,
            relative_norm=float(update.norm() / w["h55.A"].norm()),
            rank=int(torch.linalg.matrix_rank(update)),
        )
        runs.append(row)
        changes.append(update)
        log(
            blend,
            row["unrepaired"]["correct"],
            row["correct"],
            row["restored"],
            row["kept"],
            len(row["losses"]),
            row["relative_norm"],
        )
    allowed = [
        i
        for i, r in enumerate(runs)
        if sum(abs(float(t.split("@")[1])) for t in PLAN.split(","))
        + sum(abs(g) for g in r["blend"].values())
        <= 2.5
        and r["kept"] == len(win)
        and r["restored"] == len(loss)
        and not r["losses"]
        and r["relative_norm"] < 0.20
    ]
    need(allowed, "no feasible candidate")
    best = max(allowed, key=lambda i: (runs[i]["correct"], -runs[i]["relative_norm"]))
    save_file(
        {"step" + str(i): s for i, s in enumerate(changes)}, out / "deltas.safetensors"
    )
    write(
        out / "freeze.json",
        dict(
            host=read(MODEL / "experiment.json")["model"],
            plan=PLAN,
            baseline=sha(PRE / "prospect/result.json"),
            panel=sha(LAB / "reserved.npz"),
            changes=sha(out / "deltas.safetensors"),
            chosen=best,
            trials=runs,
            protected=int(keep.sum()),
        ),
    )


def evaluate(out):
    rec = read(out / "freeze.json")
    need(
        sha(out / "deltas.safetensors") == rec["changes"]
        and sha(LAB / "reserved.npz") == rec["panel"],
        "lock changed",
    )
    i = rec["chosen"]
    blend = rec["trials"][i]["blend"]
    w = load_file(PRE / "deep/native.safetensors")
    word = load_file(LAB / "concepts.safetensors")["word"]
    changes = load_file(out / "deltas.safetensors")
    f, y = features(LAB / "reserved.npz", LAB / "blind.safetensors")
    z = apply(f, w, word, blend, changes["step" + str(i)])
    ref = f["z3"].argmax(1)
    s = {
        "two": f["z2"],
        "three": f["z3"],
        "eye": f["eye"],
        "p21": f["p21"],
        "p23": f["p23"],
        "constrained_only": apply(f, w, word, {}, changes["step0"]),
        "blend_only": design(f, w, blend)[1] @ word.T,
        "repaired": z,
    }
    rows = {k: summary(v.argmax(1), y, ref) for k, v in s.items()}
    write(
        out / "heldout.json",
        dict(frozen=sha(out / "freeze.json"), truth=y.tolist(), results=rows),
    )
    log(
        "held out",
        i,
        {k: (r["correct"], len(r["wins"]), len(r["losses"])) for k, r in rows.items()},
    )


if __name__ == "__main__":
    out = Path(sys.argv[1])
    fit(out)
    evaluate(out)
