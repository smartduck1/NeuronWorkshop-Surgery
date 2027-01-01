"""Predict joint decisions and failure probabilities for unseen input rows without changing the model."""

from time import perf_counter

import torch
from challenge_alarm import lexical
from conserved import distribution, train_evidence
from deep_data import arguments, digest_items, roster, train_y
from joint_fit import IN, OUT
from pair_baselines import test_panels
from pair_inputs import panels
from pair_trace import direct, material, patch
from study import file_hash, read, store
from verdict import check


def rank_channels(d, w, ch, y):
    """Rank by change to target-versus-strongest-rival margin on exposed flips, with no holdout data."""
    a = w["wi"] + ch[IN]
    b = w["wo"] + ch[OUT]
    old = torch.relu(d["x"] @ w["wi"].T)
    new = torch.relu(d["x"] @ a.T)
    first = d["votes"]
    last = direct(d, w, a, b).argmax(1)
    lost = (first == y) & (last != y)
    won = (first != y) & (last == y)
    rival = torch.where(lost, last, first)
    directions = (w["head"][y] - w["head"][rival]) * d["scale"][:, None]
    diff = new * (directions @ b) - old * (directions @ w["wo"])
    benefit = diff[won].mean(0) + diff[lost].mean(0)
    order = benefit.argsort(stable=True)
    return order.tolist()


def proposals(ch, order):
    """Four strengths, then four disjoint channel groups at unit strength."""
    v = {}
    for strength in (0.5, 0.75, 1.0, 1.25):
        v[f"s{int(100 * strength)}"] = (ch[IN] * strength, ch[OUT] * strength)
    for i, idx in enumerate(torch.tensor(order).chunk(4)):
        mask = torch.zeros(len(order))
        mask[idx] = 1.0
        v[f"g{i + 1}"] = (ch[IN] * mask[:, None], ch[OUT] * mask[None, :])
    return v


def forecast(d, w, edits):
    """Requires a bias-free final ReLU, residual, positive row rescaling and a linear class head."""
    x, h = d["x"], d["h"]
    wi, wo, head = w["wi"], w["wo"], w["head"]
    check(
        x.ndim == 2
        and len(x) > 0
        and h.ndim == 2
        and h.shape[0] == x.shape[0]
        and wi.ndim == 2
        and wi.shape[1] == x.shape[1]
        and wo.shape == (h.shape[1], wi.shape[0])
        and head.ndim == 2
        and head.shape[1] == h.shape[1]
        and head.shape[0] >= 2,
        "Bad residual, matrix or head dimensions",
    )
    check(bool(edits), "No candidate edits")
    for key, (di, do) in edits.items():
        check(
            isinstance(key, str) and key and "+" not in key,
            "Each edit needs a nonempty unique key without '+'",
        )
        check(
            di.shape == wi.shape
            and do.shape == wo.shape
            and di.dtype == wi.dtype
            and do.dtype == wo.dtype,
            "Edit shape or dtype differs from the target",
        )
        check(torch.isfinite(di).all() and torch.isfinite(do).all(), "Nonfinite edit")
    f = torch.relu(x @ wi.T)
    q = wo.T @ head.T
    base = h @ head.T + f @ q
    check(
        torch.isfinite(base).all() and torch.equal(base.argmax(1), d["votes"]),
        "Base disagreement",
    )

    def choices(z):
        check(torch.isfinite(z).all(), "Nonfinite forecast")
        return z.argmax(1).tolist()

    delta = {k: ((wo + b) - wo).T @ head.T for k, (_, b) in edits.items()}
    r = {k: f @ v for k, v in delta.items()}
    result = {}
    for k, (a, _) in edits.items():
        change = torch.relu(x @ (wi + a).T) - f
        l = change @ q
        left = choices(base + l)
        for j in edits:
            if j[0] != k[0]:
                continue
            additive = base + l + r[j]
            pair = additive + change @ delta[j]
            result[k + "+" + j] = {
                "left": left,
                "right": choices(base + r[j]),
                "linear": choices(additive),
                "both": choices(pair),
            }
    return result


def settings(f):
    old = patch(f)
    repair = patch(f, "pair")
    d, w, _ = material(f, "reserve2")
    y = torch.tensor(read(f / "transform/joint-stock-reserve2.json")["truth"])
    return old, repair, rank_channels(d, w, old, y)


def after(w, ch):
    return {**w, "wi": w["wi"] + ch[IN], "wo": w["wo"] + ch[OUT]}


def run(a):
    f = a.folder
    p = f / "transform"
    old, repair, order = settings(f)
    ds = roster(f)
    cal = panels(f)["pcal"]
    new = test_panels(f)
    train = ds["reference"][:28000]
    predict = lexical(f, train)

    def evidence(k, items):
        d, w, key = material(f, k)
        check(digest_items(items) == key, "Wrong input digest")
        joint = after(w, old)
        final = after(joint, repair)
        pool = {"lexical": predict(items)}
        for tag, mat in (("cautious", w), ("joint", joint), ("repair", final)):
            pool[tag] = direct(d, w, mat["wi"], mat["wo"]).numpy()
        return d, w, joint, pool

    _, _, _, cal_scores = evidence("pcal", cal)
    model = train_evidence(cal_scores, list(cal_scores), train_y(f, cal).numpy())
    store(
        p / "pair-plan.json",
        {
            "policy": file_hash(p / "pair-policy.json"),
            "order": order,
            "teacher": model,
            "cal": digest_items(cal),
            "lexical": digest_items(train),
            "test": {k: digest_items(v) for k, v in new.items()},
            "threshold": 0.5,
            "review": 0.2,
            "ranking": "sum probability of correct parent on flips, where neither isolated matrix flips",
        },
    )
    print("Locked calibration", model, flush=True)
    for k, items in new.items():
        d, w, joint, pool = evidence(k, items)
        belief = distribution(pool, model)
        before = pool["cautious"].argmax(1).tolist()
        middle = pool["joint"].argmax(1).tolist()
        start = perf_counter()
        scans = forecast(d, w, proposals(old, order))
        scans.update(
            forecast(
                {**d, "votes": torch.tensor(middle)},
                joint,
                {"repair": (repair[IN], repair[OUT])},
            )
        )
        seconds = perf_counter() - start
        check(
            scans["s100+s100"]["both"] == middle
            and scans["repair+repair"]["both"] == pool["repair"].argmax(1).tolist(),
            "Endpoint disagreement",
        )
        store(
            p / f"pair-preview-{k}.json",
            {
                "plan": file_hash(p / "pair-plan.json"),
                "items": digest_items(items),
                "base": before,
                "belief": belief.tolist(),
                "scans": scans,
            },
        )
        print(
            "Predicted",
            k,
            len(scans),
            "pairs in",
            round(seconds, 3),
            "seconds after capture",
            flush=True,
        )


if __name__ == "__main__":
    run(arguments(__doc__))
