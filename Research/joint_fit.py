"""Fit two existing FFN matrices, then solve remaining multiclass inequalities in the new feature space."""

import torch
from deep_data import arguments, digest_items, train_y
from deep_fit import EDIT, restore_delta, save
from expand_guards import earlier
from joint_capture import blocks
from margin_repair import coverage, protect
from study import file_hash, read, store
from torch.nn import functional as F
from verdict import check

IN = EDIT[-1].replace(".wo.", ".wi.")
OUT = EDIT[-1]


def train(x, h, scale, t, nguard, mat, conflicts=None):
    head = mat["head"]
    wi = mat["wi"]
    wo = mat["wo"]
    projection = wo.T @ head.T
    offset = h @ head.T

    def scores(ix):
        return (
            offset[ix] + torch.relu(x[ix] @ (wi + delta).T) @ (projection + move)
        ) * scale[ix, None]

    delta = torch.zeros_like(wi, requires_grad=True)
    move = torch.zeros_like(projection, requires_grad=True)
    logs = []
    torch.manual_seed(74213)
    with torch.enable_grad():
        opt = torch.optim.Adam(
            [{"params": [delta], "lr": 0.0018}, {"params": [move], "lr": 0.014}]
        )
        for epoch in range(7):
            for ix in torch.randperm(len(t)).split(128):
                z = scores(ix)
                ce = F.cross_entropy(z * 1.45, t[ix], reduction="none")
                loss = (
                    (ce * torch.where(ix < nguard, 0.65, 1.0)).mean()
                    + 0.02 * delta.square().mean()
                    + 0.001 * move.square().mean()
                )
                if conflicts is not None:
                    rival, priority = conflicts
                    j = torch.arange(len(ix))
                    gap = z[j, t[ix]] - z[j, rival[ix]]
                    loss = loss + (priority[ix] * F.relu(0.5 - gap)).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            with torch.no_grad():
                pred = torch.cat(
                    [scores(i).argmax(1) for i in torch.arange(len(t)).split(256)]
                )
                log = {
                    "epoch": epoch + 1,
                    "guard_errors": int((pred[:nguard] != t[:nguard]).sum()),
                    "practice_errors": int((pred[nguard:] != t[nguard:]).sum()),
                }
                logs.append(log)
                print(log, flush=True)
    # Discard any common offset in the four output scores before lifting the correction.
    move = move.detach() - move.detach().mean(1, keepdim=True)
    change = torch.linalg.pinv(head) @ move.T
    delta = delta.detach()
    return constrain(x, h, t, nguard, mat, delta, change, logs)


def constrain(x, h, t, nguard, mat, delta, change, logs):
    wi, wo, head = mat["wi"], mat["wo"], mat["head"]
    new = wi + delta
    features = torch.relu(x[:nguard] @ new.T)
    residual = h[:nguard] + features @ (wo + change).T
    norms = torch.rsqrt(residual.square().mean(1) + 1e-6)
    scores0 = (residual @ head.T) * norms[:, None]
    selected = scores0.argmax(1) != t[:nguard]
    rounds = []
    patch = torch.zeros_like(change)
    for _ in range(20):
        if not selected.any():
            break
        subset = {
            "head": head,
            "x": features[selected],
            "y": residual[selected],
            "scale": norms[selected],
        }
        patch, stats = protect(
            subset, t[:nguard][selected].numpy(), margin=0.10, ridge=0.3
        )
        out = (residual + features @ patch.T) @ head.T
        misses = out.argmax(1) != t[:nguard]
        rounds.append(
            {"active": int(selected.sum()), "lost": int(misses.sum()), "stats": stats}
        )
        print("Guards", int(selected.sum()), int(misses.sum()), flush=True)
        check(not (misses & selected).any(), "Unsatisfied active constraint")
        if not misses.any():
            break
        selected |= misses
    final = h[:nguard] + features @ (wo + (change + patch)).T
    check(torch.equal((final @ head.T).argmax(1), t[:nguard]), "Guard violation")
    return {IN: delta, OUT: change + patch}, logs, rounds


def run(a):
    f = a.folder
    p = f / "transform"
    ds = blocks(f)
    x = []
    h = []
    scale = []
    truth = []
    used = {}
    sources = {}
    for k, items in ds.items():
        if k == "reserve2":
            continue
        info = read(p / f"joint-input-{k}.json")
        check(info["items"] == digest_items(items), "Wrong order")
        state = restore_delta(f, info["record"])
        if not x:
            mat = restore_delta(f, info["model"])
        if k == "practice":
            y = train_y(f, items)
            idx = torch.arange(len(y))
            n = sum(map(len, truth))
        else:
            if k == "novel":
                ref = p / "novel-scored.json"
                r = read(ref)
                v, y = r["actual"], r["truth"]
            else:
                ref = p / f"expanded-{k}.json"
                v, y, _ = earlier(p, k)
                v["expanded"] = read(ref)["actual"]
            check(
                state["votes"].tolist() == v["cautious" if k == "novel" else "old"],
                "Cautious checkpoint differs",
            )
            idx = torch.from_numpy(coverage(v, y)).nonzero().flatten()
            sources[k] = file_hash(ref)
            used[k] = idx.tolist()
            y = torch.tensor(y)
        for seq, name in ((x, "x"), (h, "h"), (scale, "scale")):
            seq.append(state[name][idx])
        truth.append(y[idx])
    change, logs, rounds = train(*[torch.cat(q) for q in (x, h, scale, truth)], n, mat)
    entry = save(f, "joint", change)
    store(
        p / "joint-policy.json",
        {
            "weights": entry,
            "checkpoint": "mix17",
            "sources": sources,
            "guard": used,
            "n": n,
            "practice": digest_items(ds["practice"]),
            "reserve": digest_items(ds["reserve2"]),
            "epochs": logs,
            "rounds": rounds,
            "relative_change": {
                k: float(v.norm() / mat["wi" if k == IN else "wo"].norm())
                for k, v in change.items()
            },
        },
    )


if __name__ == "__main__":
    run(arguments(__doc__))
