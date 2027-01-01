"""Fit a compact constrained transport edit with a metric penalizing drift in the already working feature space."""

from base195 import *
from repair194 import (
    features,
    protect,
    summary,
    F,
    torch,
    save_file,
    load_file,
    safe_open,
    np,
)


def panels():
    for key, panel, file in [
        ("known", PRE / "prospect/replica.npz", LAB / "known.safetensors"),
        ("blind", LAB / "reserved.npz", LAB / "blind.safetensors"),
    ]:
        f, y = features(panel, file)
        yield key, f, y


def solve(x, score, y, keep, scale, margin):
    # Under metric I + scale X^T X, transform first, project and undo the transform.
    if scale:
        gram = x.T @ x
        gram.mul_(scale).diagonal().add_(1.0)
        L = torch.linalg.cholesky(gram)
        xt = torch.linalg.solve_triangular(L, x.T, upper=False).T.contiguous()
    else:
        xt = x
    step, history = protect(xt, score, y, keep, margin)
    need(history[-1] == 0, "unresolved constraints")
    if scale:
        step = torch.linalg.solve_triangular(L.T, step, upper=True)
    return step, history


def loadbase():
    with safe_open(PARENT / "model.safetensors", framework="pt") as src:
        return {k[6:]: src.get_tensor(k) for k in src.keys() if k.startswith("route.")}


def inputs(w, f):
    b = f["h55"]
    x = F.normalize(b - w["h55.center"])
    extra = sum(
        float(s.split("@")[1]) * (f[s.split(">")[0]] @ w["write"])
        for s in read(PARENT / "experiment.json")["program"].split(",")
        if ">answer@" in s
    )
    return x, F.normalize(b) * 0.26 + extra


def fit(out):
    out.mkdir()
    old = read(PRE / "prospect/result.json")
    recent = read(LAB / "approved/heldout.json")["results"]["repaired"]
    w = loadbase()
    word = load_file(LAB / "concepts.safetensors")["word"]
    rows = []
    cols = []
    keep = []
    base = []
    prior = []
    for key, f, y in panels():
        x, o = inputs(w, f)
        z = o + ((x @ w["h55.A"]) @ w["write"])
        p = (z @ word.T).argmax(1)
        need(
            p.tolist() == read(LAB / "approved/live.json")["results"][key]["pred"],
            "old capture differs",
        )
        anchor = p == y
        retain = anchor | (f["z3"].argmax(1) == y)
        if key == "known":
            retain |= f["z2"].argmax(1) == y
        rows.append(x)
        cols.append(z)
        keep.append(retain)
        base.append(p)
        prior.append(y)
    n = len(rows[0])
    x, z, keep, b, y = map(torch.cat, [rows, cols, keep, base, prior])
    add = torch.where(keep & (b != y))[0]
    need(
        add.tolist() == (n + np.array(recent["losses"])).tolist(),
        "different regressions",
    )
    scores = z @ word.T
    weights = {}
    entries = []
    for index, scale in enumerate([0.0, 0.1, 1.0, 10.0]):
        step, trace = solve(x, scores, y, keep, scale, 4.0)
        delta = (
            torch.linalg.solve((w["write"] @ word.T).double().T, step.double().T)
            .T.float()
            .contiguous()
        )
        candidate = (z + (x @ delta) @ w["write"]) @ word.T
        pred = candidate.argmax(1)
        correct = pred == y
        guard = b == y
        before = (scores[guard] / 9).softmax(-1)
        after = (candidate[guard] / 9).log_softmax(-1)
        drift = float(F.kl_div(after, before, reduction="batchmean"))
        ratio = float(delta.norm() / w["h55.A"].norm())
        result = dict(
            scale=scale,
            rank=int(torch.linalg.matrix_rank(delta)),
            relative=ratio,
            history=trace,
            drift=drift,
            eligible=bool(correct[keep].all() and ratio <= 0.1),
            protected=int(keep.sum()),
            recover=int(correct[add].sum()),
            new_wins=int(correct[n:][recent["wins"]].sum()),
            previous_wins=int(correct[old["wins"]].sum()),
            old_restored=int(correct[old["losses"]].sum()),
            known=summary(pred[:n], y[:n], b[:n]),
            recent=summary(pred[n:], y[n:], b[n:]),
        )
        weights["change" + str(index)] = delta
        entries.append(result)
        log(
            index,
            result["eligible"],
            ratio,
            drift,
            result["known"]["correct"],
            result["recent"]["correct"],
            result["new_wins"],
            result["recover"],
        )
    selected = min(
        [i for i, row in enumerate(entries) if row["eligible"]],
        key=lambda i: entries[i]["drift"],
    )
    save_file(weights, out / "deltas.safetensors")
    write(
        out / "lock.json",
        dict(
            host=read(PARENT / "experiment.json")["model"],
            program=read(PARENT / "experiment.json")["program"],
            previous=sha(LAB / "approved/heldout.json"),
            panel=sha(WORK / "unseen.npz"),
            delta=sha(out / "deltas.safetensors"),
            code=sha(__file__),
            selected=selected,
            decision="minimum KL drift on preserved 194 successes among feasible edits",
            trials=entries,
        ),
    )
    log("locked", selected)


if __name__ == "__main__":
    fit(Path(sys.argv[1]))
