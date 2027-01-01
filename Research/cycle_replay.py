"""Lock scores before revealing either test key, then replay the actual three-step correction through full T5."""

import torch
from challenge_alarm import lexical
from conserved import distribution, train_evidence
from cycle_fit import all_panels
from deep_data import arguments, digest_items, roster, train_y
from deep_fit import install
from joint_fit import IN, OUT
from pair_baselines import stock
from pair_scan import after, forecast
from pair_trace import direct, explain, material, patch
from pair_transfer import labels
from prospective import build, grid, load
from study import file_hash, read, store
from verdict import check


def preview(f, ds, policy, prev, change):
    p = f / "transform"
    score = lexical(f, roster(f)["reference"][:28000])

    def evidence(k):
        d, w, key = material(f, k)
        check(key == digest_items(ds[k]), "Input mismatch")
        for delta in prev:
            w = after(w, delta)
        base = direct(d, w, w["wi"], w["wo"])
        new = direct(d, w, w["wi"] + change[IN], w["wo"] + change[OUT])
        return (
            d,
            w,
            {
                "prior": base.numpy(),
                "candidate": new.numpy(),
                "independent": score(ds[k]),
            },
        )

    _, _, cal = evidence("select")
    rule = train_evidence(cal, list(cal), train_y(f, ds["select"]).numpy())
    result = {}
    for k in policy["holdout"]:
        d, w, m = evidence(k)
        base = torch.tensor(m["prior"]).argmax(1)
        scans = forecast({**d, "votes": base}, w, {"step": (change[IN], change[OUT])})[
            "step+step"
        ]
        check(
            scans["both"] == m["candidate"].argmax(1).tolist(),
            "Coupled forecast mismatch",
        )
        result[k] = {
            "prior": base.tolist(),
            "scan": scans,
            "prob": distribution(m, rule).tolist(),
        }
    store(
        p / "cycle-lock.json",
        {
            "policy": file_hash(p / "cycle-policy.json"),
            "views": result,
            "estimator": rule,
            "threshold": 0.5,
            "review": 0.2,
        },
    )


def run(a):
    f = a.folder
    p = f / "transform"
    policy = read(p / "cycle-policy.json")
    ds = all_panels(f)
    prev = [patch(f), patch(f, "pair")]
    change = patch(f, "cycle")
    if not (p / "cycle-lock.json").exists():
        preview(f, ds, policy, prev, change)
    proof = read(p / "cycle-lock.json")
    check(proof["policy"] == file_hash(p / "cycle-policy.json"), "Candidate drift")
    lock = file_hash(p / "cycle-lock.json")
    tok, m, c, d = load(a)
    install(m, build(d, grid()["mix17"]))
    for delta in prev:
        install(m, delta)
    for stage in ("before", "after"):
        if stage == "after":
            install(m, change)
        for k in [*policy["holdout"], *policy["guard"]]:
            if stage == "before" and k in policy["guard"]:
                continue
            dest = p / f"cycle-{stage}-{k}.json"
            if dest.exists():
                check(read(dest)["lock"] == lock, "Stale votes")
                continue
            cached, w, identity = material(f, k)
            check(identity == digest_items(ds[k]), "Wrong order")
            for delta in prev:
                w = after(w, delta)
            if stage == "after":
                w = after(w, change)
            expect = direct(cached, w, w["wi"], w["wo"]).argmax(1).tolist()
            actual = stock(tok, m, c, ds[k], 43)
            check(expect == actual, "Full forward mismatch")
            if k in policy["holdout"]:
                row = proof["views"][k]
                check(
                    actual
                    == (row["prior"] if stage == "before" else row["scan"]["both"]),
                    "Fresh preview drift",
                )
            store(dest, {"lock": lock, "items": identity, "votes": actual})
            print("Checked", stage, k, len(actual), flush=True)
    for k in policy["holdout"]:
        y = train_y(f, ds[k]).tolist() if k == "untouched" else labels(f, ds[k])
        d, w, _ = material(f, k)
        for delta in prev:
            w = after(w, delta)
        rows, v = explain(d, w, w["wi"] + change[IN], w["wo"] + change[OUT])
        view = proof["views"][k]
        check(
            v == [view["prior"], *(view["scan"][z] for z in ("left", "right", "both"))],
            "Trace disagreement",
        )
        loss = [row for row in rows if row["votes"][0] == y[row["index"]]]
        gain = sum(row["votes"][3] == y[row["index"]] for row in rows)
        store(p / f"cycle-grade-{k}.json", {"truth": y, "losses": loss, "lock": lock})
        print("Unseen", k, "gains", gain, "losses", len(loss), flush=True)


if __name__ == "__main__":
    run(arguments(__doc__))
