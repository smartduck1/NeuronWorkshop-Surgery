"""Cross-check fitting results, causal probes, unseen panels, repair attempts and scoped expert records."""

from __future__ import annotations

import json
import math

from research import ROOT, SEEDS, call, digest, read, require, trial

STAGES = [
    ("healing", "healing/trained"),
    ("stress", "healing/stress"),
    ("challenge", "healing/harder"),
    ("coherence", "healing/coherent"),
    ("counterpath", "selfrepair/fresh"),
    ("inhibit", "selfrepair/last"),
    ("crossbook", "selfrepair/transfer"),
    ("speechtest", "selfrepair/addresses"),
    ("delayed", "feedback/fresh"),
    ("relay", "relay/results"),
]


def run(folder, download):
    if not (folder / "evaluation/rectified-lock.json").exists():
        trial(folder, download)
    for name, file in STAGES:
        if not (folder / (file + ".json")).exists():
            print("Running", name, flush=True)
            call(
                name + ".py",
                folder,
                *(["--download"] if name == "speechtest" and download else []),
            )
    audit(folder, live=True)


def locked(folder, result, manifest):
    table = read(folder / (result + ".json"))
    path = folder / (manifest + ".json")
    require(table["lock"] == digest(path), "Results no longer match " + str(path))
    return table, read(path)


def total(rows):
    require(rows, "Empty score table")
    for r in rows:
        require(all(math.isfinite(x) for x in r["nll"]), "Nonfinite score")
        require(
            all(
                type(v) is int and 0 <= v <= r["n"] for k, v in r.items() if k != "nll"
            ),
            "Count out of range",
        )
        require(
            r["prior"] == r["native"] + r["old_wins"] - r["old_losses"]
            and r["now"] == r["native"] + r["wins"] - r["losses"]
            and r["missed"] == r["losses"] + r["old_wins"] - r["wins_retained"]
            and r["required"] == r["native"] + r["old_wins"]
            and r["missed"] == r["dropped"] + r["old_losses"] - r["recovered"]
            and r["recovered"] <= r["old_losses"]
            and r["wins_retained"] <= min(r["old_wins"], r["wins"]),
            "Wrong gain accounting",
        )
    return {k: sum(r[k] for r in rows) for k in rows[0] if k != "nll"}


def aggregate(d):
    require(set(d) == {str(s) for s in SEEDS}, "Seed coverage")
    return {k: total([r[k] for r in d.values()]) for k in next(iter(d.values()))}


def validate_files(folder, node):
    if isinstance(node, list):
        for child in node:
            validate_files(folder, child)
    if isinstance(node, dict):
        if "file" in node and "sha256" in node:
            path = (folder / node["file"]).resolve()
            require(
                path.is_relative_to(folder.resolve())
                and digest(path) == node["sha256"],
                "Untrusted checkpoint",
            )
        for child in node.values():
            validate_files(folder, child)


def feedback(folder, external_result, training):
    data, lock = locked(folder / "feedback", "fresh", "lock")
    recent = {}
    process = []
    newcases = []
    learned = []
    fit = []
    for s in map(str, SEEDS):
        record = read(folder / f"feedback/{s}/results.json")
        newcases += record["cases"]
        seq = record["passes"]
        require(
            len(seq) == 5 and seq[-1]["checkpoint"] == lock["models"][s],
            "Missing feedback checkpoint",
        )
        for i, v in enumerate(seq):
            require(
                v["before_feedback"]["n"] == 10240
                and v["after_feedback"]["n"] == (i + 1) * 10240
                and not v["after_feedback"]["missed"],
                "Incorrect feedback window",
            )
            process.append(v["before_feedback"])
        learned.append(seq[-1]["after_feedback"])
        fit += record["known"]
        r = data["scores"][s]
        t = total(list(r["per_address"].values()))
        require(
            len(r["per_address"]) == 32 and all(t[k] == r["revised"][k] for k in t),
            "Later address accounting",
        )
        recent[s] = {k: r[k] for k in ("revised", "against_frozen")}
    before = total(process)
    after = total(learned)
    fit = total(fit)
    require(not fit["missed"] and fit["now"] >= training["now"], "Old guard dropped")
    require(
        len(newcases) == after["old_losses"] == external_result["transfer"]["losses"]
        and after["old_wins"] == external_result["transfer"]["wins"],
        "Causal coverage",
    )
    require(
        all(
            r["revert_restores"]
            and r["path"][r["first"]] != r["target"]
            and r["boost"] >= r["margin"]
            for r in newcases
        ),
        "Incorrect intervention",
    )
    return {
        "pre": before,
        "post": after,
        "traces": newcases,
        "test": aggregate(recent),
        "fit": fit,
        "later": {
            k: total([a["per_address"][k] for a in data["scores"].values()])
            for k in data["scores"]["157"]["per_address"]
        },
    }


def summarize(folder, live=False):
    sig = folder / "selfrepair"
    source = folder / "healing"
    fresh, seal = locked(sig, "fresh", "seal")
    last, final = locked(sig, "last", "last-lock")
    novel, transfer = locked(sig, "transfer", "transfer-lock")
    external, ext = locked(sig, "addresses", "addresses-lock")
    require(transfer["models"] == ext["models"], "Address models changed")
    require(
        set(final["test"]).isdisjoint(z for pair in seal["pairs"] for z in pair),
        "Holdout overlap",
    )
    require(
        not set(transfer["pair"]).intersection(
            z for pair in transfer["training"] for z in pair
        ),
        "Reader overlap",
    )
    require(
        len(fresh["scores"]) == 3 and len(last["scores"]) == 4,
        "Missing evaluation panel",
    )
    for pair, ts in fresh["scores"].items():
        for seed, t in ts.items():
            require(
                all(last["scores"][pair][seed][k] == v for k, v in t.items()),
                "Repeat test differed",
            )
    fsum = {pair: aggregate(ts) for pair, ts in last["scores"].items()}
    trace = []
    fits = {k: [] for k in ("shared", "independent", "inhibit", "transfer")}
    addr, per = {}, {}
    for seed in SEEDS:
        s = str(seed)
        base = read(sig / s / "fitting.json")
        control = read(sig / s / "inhibition.json")
        update = read(sig / s / "transfer.json")
        speeches = external["scores"][s]
        pred = speeches["replay"]
        require([p["batch"] for p in pred] == [1, 31, 1024], "Missing reload probes")
        for p in pred:
            require(
                p["predictions"] == [r["target"] for r in base["cases"]],
                "Regression on replay",
            )
        for k, record in [
            ("shared", base["shared"]),
            ("independent", base["independent"]),
            ("inhibit", control["inhibit"]),
            ("transfer", update),
        ]:
            ck = record["checkpoint"]
            if k == "transfer":
                require(ck == transfer["models"][s], "Reader checkpoint")
            else:
                require(ck == final["models"][s][k], "Guard checkpoint")
                if k != "inhibit":
                    require(ck == seal["models"][s][k], "First test checkpoint")
            fit = record["known"]
            require(
                len(fit) == 4 and all(not r["missed"] for r in fit),
                "Protection failure",
            )
            fits[k] += fit
        for a, b in zip(base["cases"], control["cases"], strict=True):
            require(
                all(a[k] == v for k, v in b.items() if k != "inhibit"), "Trace mismatch"
            )
            path = a["path"]
            require(
                len(path) == 9
                and path[0] == a["left"]
                and path[-1] == a["right"]
                and a["loss"] == (a["target"] == a["left"]),
                "Invalid trajectory",
            )
            require(
                0 <= a["crossing"] <= 1.00001
                and a["first"]
                == next(
                    i for i, t in enumerate(path) if (t != a["target"]) == a["loss"]
                ),
                "Invalid crossing",
            )
            require(
                a["shared"] == a["independent"] == b["inhibit"] == a["target"],
                "Trace prediction",
            )
            trace.append({**a, "inhibit": b["inhibit"]})
        per[s] = speeches["per_speech"]
        require(len(per[s]) == 25, "Missing address")
        addr[s] = speeches["vs_native"]
        for k in ("strict", "transfer"):
            v = total([r[k] for r in per[s].values()])
            require(
                v["now"] == addr[s][k]["now"]
                and v["native"] == addr[s]["guard"]["now"],
                "Address mismatch",
            )
    gained = sum(not c["loss"] for c in trace)
    lost = len(trace) - gained
    require(
        (lost, gained) == (37, 47) and len({(q["seed"], q["id"]) for q in trace}) == 84,
        "Missing change",
    )
    fits = {k: total(v) for k, v in fits.items()}
    require(fits["inhibit"]["required"] == 142739, "Protection coverage")
    require(
        fits["transfer"]["native"] == fits["inhibit"]["now"], "Changed transfer parent"
    )
    study = {}
    trains = read(source / "trained.json")
    require(
        not set(trains["train"]).intersection(trains["holdout"]), "Mixed recovery seeds"
    )
    for stage, lock in [
        ("stress", "plan"),
        ("harder", "harder-lock"),
        ("coherent", "coherent-lock"),
    ]:
        result, plan = locked(source, stage, lock)
        if stage == "stress":
            require(plan["learned"] == trains, "Rule changed")
        else:
            require(
                plan.get("checkpoint", plan.get("rule")) == trains["checkpoint"],
                "Different protection rule",
            )
        require(
            plan["seeds"] == trains["holdout"] and len(result["runs"]) == 135,
            "Stress plan",
        )
        summaries = {}
        for f in sorted({r["fault"] for r in result["runs"]}):
            rows = [r for r in result["runs"] if r["fault"] == f]
            require(
                len(rows) == 15
                and {(r["seed"], r["cycle"]) for r in rows}
                == {(s, i) for s in trains["holdout"] for i in range(1, 6)},
                "Missing trial",
            )
            scores = {}
            for method in plan["methods"]:
                q = [r[method] for r in rows]
                require(
                    all(
                        v["observed"] == v["corrected"] + v["abstained"]
                        and 0 <= v["new_misses"] <= v["changed_after"] <= v["n"]
                        and abs(v["right_before"] - v["right_restored"])
                        <= v["changed_after"]
                        for v in q
                    ),
                    "Fault accounting",
                )
                scores[method] = {
                    k: sum(r[k] for r in q)
                    for k in (
                        "changed_before",
                        "changed_after",
                        "new_misses",
                        "n",
                        "abstained",
                    )
                }
                scores[method]["perfect"] = sum(r["changed_after"] == 0 for r in q)
            require(
                len({v["changed_before"] for v in scores.values()}) == 1,
                "Inconsistent faults",
            )
            summaries[f] = scores
        study[stage] = summaries
    rr = read(folder / "relay/results.json")
    queue = {}
    for k in dict.fromkeys(r["policy"] for r in rr["runs"]):
        rows = [v for v in rr["runs"] if v["policy"] == k]
        require(
            len(rows) == 32
            and all(
                v["n"] == v["complete"] + v["open"]
                and 0 <= v["right"] <= v["complete"]
                and 0 < v["spent"] <= rr["credits"].get(k, 7)
                for v in rows
            ),
            "Relay accounting",
        )
        queue[k] = {
            key: sum(r[key] for r in rows)
            for key in ("n", "loads", "right", "complete", "open")
        }
    require(
        [v["digest"] for v in rr["runs"] if v["policy"] == "auto"]
        == [v["digest"] for v in rr["runs"] if v["policy"] == "individual"],
        "Queue changed result",
    )
    if live:
        for tree in (sig, source, folder / "feedback"):
            for p in tree.rglob("*.json"):
                validate_files(folder, read(p))
    else:
        sample = read(ROOT / "sample" / "models.json")
        validate_files(ROOT / "sample", sample)
        for key, entry in (
            ("protected", trains["checkpoint"]),
            ("inhibit", final["models"]["157"]["inhibit"]),
            ("transfer", transfer["models"]["157"]),
            ("revised", read(folder / "feedback/lock.json")["models"]["157"]),
        ):
            require(
                sample[key]["sha256"] == entry["sha256"], "Mismatched sample export"
            )
    external_result = {
        k: total([speech[k] for d in per.values() for speech in d.values()])
        for k in ("transfer", "strict")
    }
    history = {}
    for name in next(iter(per.values())):
        history[name] = {
            key: total([d[name][key] for d in per.values()]) for key in external_result
        }
    return {
        "feedback": feedback(folder, external_result, fits["transfer"]),
        "losses": lost,
        "wins": gained,
        "trace": trace,
        "fitting": fits,
        "holdouts": fsum,
        "transfer": aggregate(novel["scores"]),
        "addresses": aggregate(addr),
        "new": external_result,
        "history": history,
        "stress": study,
        "relay": queue,
    }


def audit(folder, live=False):
    d = summarize(folder, live)
    print(
        "New Chain Trace cases",
        d["losses"],
        "losses recovered and",
        d["wins"],
        "wins retained in fit",
    )
    print(
        "Changed after growth",
        d["stress"]["stress"]["growth"]["trained"]["changed_after"],
    )
    for mode, row in d["new"].items():
        print(
            "Unseen addresses against inhibition",
            mode,
            row["wins"],
            "gained",
            row["losses"],
            "lost",
        )
    later = d["feedback"]["test"]["revised"]
    print(
        "Later addresses against inhibition",
        later["wins"],
        "gained",
        later["losses"],
        "lost",
    )
    return d


def demo():
    import torch
    from healing import contact, install
    from study import restore

    sample = ROOT / "sample"
    rec = read(sample / "models.json")["protected"]
    m = restore(sample, rec)
    rng = torch.Generator().manual_seed(9301)
    x = torch.randint(32, 123, (512, 16), generator=rng)
    with torch.no_grad():
        previous = m(x)
        damaged = contact(m)
        damaged[:18] *= -1
        install(m, damaged)
        before = m.b(m.hidden(x))
        after = m(x)
        print("Memory-only repair on a fresh in-memory copy", m.last)
        print(
            "Changed decisions",
            int((previous.argmax(1) != before.argmax(1)).sum()),
            "before",
            int((previous.argmax(1) != after.argmax(1)).sum()),
            "after",
        )
        print(
            "Largest absolute logit difference", float((previous - after).abs().max())
        )
        require(digest(sample / rec["file"]) == rec["sha256"], "File modified")


def show(seed, case):
    d = summarize(ROOT / "evidence")
    row = next((r for r in d["trace"] if r["seed"] == seed and r["id"] == case), None)
    require(row is not None, "Choose one of the 84 traced positions in the report")
    print(json.dumps(row, indent=2))
