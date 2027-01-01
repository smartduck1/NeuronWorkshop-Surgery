"""Evaluate complementary pairs from saved class-score deltas. Never infer causality from a change in distance."""

from repair194 import *
import itertools


def check(x, y):
    need(
        x.ndim == 2
        and y.shape == (x.shape[0],)
        and y.dtype == torch.long
        and len(y) > 0
        and x.shape[1] >= 2,
        "shape",
    )
    need(
        torch.isfinite(x).all() and y.min() >= 0 and y.max() < x.shape[1],
        "bad logits or labels",
    )


def compare(parent, y, first, second, pair):
    for z in [parent, first, second, pair]:
        check(z, y)
        need(z.shape == parent.shape, "different tasks")
    ok, a, b, c = [z.argmax(1) == y for z in [parent, first, second, pair]]

    def ids(mask):
        return torch.where(mask)[0].tolist()

    return dict(
        wins=ids(~ok & c),
        losses=ids(ok & ~c),
        rescued_first=ids(ok & ~a & c),
        rescued_second=ids(ok & ~b & c),
        unique=ids(~a & ~b & ~ok & c),
        interference=ids(a & b & ~c),
    )


def pairs(parent, y, deltas, limit=12, focus=None):
    check(parent, y)
    need(2 <= len(deltas) <= 256 and limit > 0, "candidate count")
    if focus is None:
        focus = torch.zeros_like(y, dtype=torch.bool)
    need(
        focus.shape == y.shape and focus.dtype == torch.bool,
        "incorrect protection mask",
    )
    for v in deltas.values():
        check(v, y)
        need(v.shape == parent.shape, "different tasks")
    keep = parent.argmax(1) == y
    rows = []
    for a, b in itertools.combinations(deltas, 2):
        z = parent + deltas[a] + deltas[b]
        ok = z.argmax(1) == y
        rows.append(
            dict(
                first=a,
                second=b,
                wins=int((~keep & ok).sum()),
                losses=int((keep & ~ok).sum()),
                protected_lost=int((focus & keep & ~ok).sum()),
                correct=int(ok.sum()),
            )
        )
    rows.sort(
        key=lambda r: (
            r["protected_lost"],
            -r["correct"] + 2 * r["losses"],
            r["losses"],
        )
    )
    return rows[:limit], len(rows)


def example(out):
    out.mkdir()
    old = read(PRE / "prospect/result.json")
    w = load_file(PRE / "deep/native.safetensors")
    word = load_file(LAB / "concepts.safetensors")["word"]

    def panel(file, path):
        f, y = features(file, path)
        z = f["answer"] @ word.T
        dz = {
            f"{k}@{s}": s * ((f[k] @ w["write"]) @ word.T)
            for k in ["eye", "p21", "p23", "p17", "h33", "h39", "h47", "v21", "v23"]
            for s in [-0.2, 0.15, 0.35, 0.55, 0.85]
        }
        return z, y, dz

    z, y, dz = panel(PRE / "prospect/replica.npz", LAB / "known.safetensors")
    focus = torch.zeros_like(y, dtype=torch.bool)
    focus[old["wins"]] = True
    rows, n = pairs(z, y, dz, 10000, focus)
    rows = [r for r in rows if r["first"].split("@")[0] != r["second"].split("@")[0]]
    top = rows[0]

    def audit(z, y, dz):
        a = dz[top["first"]]
        b = dz[top["second"]]
        return compare(z, y, z + a, z + b, z + a + b)

    a = audit(z, y, dz)
    write(
        out / "selection.json",
        dict(scored=n, valid=len(rows), top=rows[:15], effects=a),
    )
    q = audit(*panel(LAB / "reserved.npz", LAB / "blind.safetensors"))
    write(
        out / "analysis.json", dict(selection=sha(out / "selection.json"), comparison=q)
    )
    log("pair", top, {k: len(z) for k, z in q.items()})


if __name__ == "__main__":
    example(Path(sys.argv[1]))
