"""Independently rebuild the union of protected successes and score two previously sealed panels."""

import math
from collections import Counter

from pair_audit import compare
from research import ROOT, call, digest, read, require
from retention_audit import paired
from trace_review import study as review
from transform_audit import checked_weights


def audit(folder, verbose=True):
    p = folder / "transform"
    policy = read(p / "cycle-policy.json")
    checked_weights(folder, policy["weights"])
    require(policy["parent"] == digest(p / "pair-policy.json"), "Different parent")
    prior = read(p / "pair-policy.json")
    lock = p / "cycle-lock.json"
    settings = read(lock)
    require(settings["policy"] == digest(p / "cycle-policy.json"), "Weights changed")
    seal = digest(lock)

    def stock(k, stage="after"):
        r = read(p / f"cycle-{stage}-{k}.json")
        require(r["lock"] == seal, "Changed forecast")
        return r

    require(
        set(policy["guard"]) == set(prior["guard"]) | {"pblind", "publisher"},
        "Panel mismatch",
    )
    detail = read(p / "cycle-witness.json")
    require(
        detail["policy"] == settings["policy"]
        and set(detail["panels"]) == {"publisher", "pblind"},
        "Witness mismatch",
    )
    total = kept = recovered = original = 0
    old = {}
    for k, indices in policy["guard"].items():
        path = p / f"pair-stock-{k}.json"
        require(policy["sources"][k] == digest(path), "Wrong parent")
        parent = read(path)
        result = stock(k)
        require(result["items"] == parent["items"], "Order drift")
        candidate = result["votes"]
        history = [parent["votes"]]
        if k in ("pblind", "publisher"):
            truth = read(p / f"pair-grade-{k}.json")["truth"]
            joint = read(p / f"pair-base-joint-{k}.json")["votes"]
            history.extend([joint, read(p / f"pair-base-cautious-{k}.json")["votes"]])
            wins = [
                i
                for i, t in enumerate(truth)
                if parent["votes"][i] == t and joint[i] != t
            ]
            lost = [
                i
                for i, t in enumerate(truth)
                if parent["votes"][i] != t and joint[i] == t
            ]
            src = p / f"pair-after-{k}.json"
            require(
                digest(src) == policy["trace"][k]
                and [r["index"] for r in read(src)["cases"]] == lost,
                "Missing traced losses",
            )
            require(
                all(candidate[i] == truth[i] for i in wins + lost),
                "Prior wins or recoveries missing",
            )
            panel = detail["panels"][k]
            require(
                [r["index"] for r in panel] == sorted(wins + lost), "Missing witness"
            )
            for r in panel:
                i = r["index"]
                v = r["votes"]
                gap = r["gap"]
                lost_case = i in lost
                target = truth[i]
                require(
                    r["kind"] == ("repaired" if lost_case else "retained")
                    and r["target"] == target == candidate[i] == v[3]
                    and len(v) == 4
                    and set(v) <= set(range(4))
                    and v[0] == parent["votes"][i]
                    and r["rival"] == (v[0] if lost_case else joint[i])
                    and len(gap) == 5
                    and math.isclose(sum(gap[:4]), gap[4], abs_tol=1e-5)
                    and gap[4] > 0
                    and (gap[0] < 0) == lost_case,
                    "Inconsistent witness",
                )
                count = r["reversed"]
                require(
                    (count is None and r["replacement"] is None and not lost_case)
                    or (
                        isinstance(count, int)
                        and 1 <= count <= 2048
                        and r["replacement"] in set(range(4)) - {target}
                    ),
                    "Invalid reversal",
                )
                for record in (r["top"], r["bottom"]):
                    require(
                        0 <= record[0] < 2048
                        and min(record[1:3]) >= 0
                        and all(math.isfinite(a) for a in record),
                        "Bad channel",
                    )
                require(r["top"][3] >= r["bottom"][3], "Rank drift")
            kept += len(wins)
            recovered += len(lost)
        else:
            truth = read(p / f"joint-stock-{k}.json")["truth"]
            original += sum(a == b for a, b in zip(parent["votes"], truth, strict=True))
        union = [i for i, t in enumerate(truth) if any(r[i] == t for r in history)]
        require(
            indices == union and set(prior["guard"].get(k, [])) <= set(indices),
            "Protection list changed",
        )
        require(all(candidate[i] == truth[i] for i in union), "Lost answer")
        total += len(indices)
        old[k] = paired(parent["votes"], candidate, truth)
    require(total == policy["n"] and recovered == policy["margins"], "Totals differ")
    require(
        set(policy["holdout"]) == set(settings["views"]) == {"untouched", "press"},
        "Missing test",
    )
    new = {}
    traces = {}
    for k, h in policy["holdout"].items():
        r = read(p / f"cycle-grade-{k}.json")
        require(r["lock"] == seal, "Wrong evaluation")
        before = stock(k, "before")
        after = stock(k)
        v = settings["views"][k]
        require(
            before["items"] == after["items"] == h
            and before["votes"] == v["prior"]
            and after["votes"] == v["scan"]["both"],
            "Forecast disagreement",
        )
        truth = r["truth"]
        new[k] = compare(
            v["prior"],
            v["scan"],
            v["scan"],
            v["prob"],
            truth,
            settings["threshold"],
            settings["review"],
        )
        require(
            [q["index"] for q in r["losses"]]
            == [
                i
                for i, t in enumerate(truth)
                if before["votes"][i] == t != after["votes"][i]
            ],
            "Missing new loss trace",
        )
        for q in r["losses"]:
            i = q["index"]
            require(
                q["votes"]
                == [
                    v["prior"][i],
                    *(v["scan"][col][i] for col in ("left", "right", "both")),
                ]
                and math.isclose(sum(q["margin"]), q["final"], abs_tol=0.0005),
                "Trace disagreement",
            )
            q["risk"] = v["prob"][i][v["prior"][i]]
            q["warn"] = q["risk"] >= settings["threshold"]
        traces[k] = r["losses"]
    pack = read(p / "cycle-precision.json")
    require(
        pack["policy"] == settings["policy"]
        and set(pack["formats"]) == {"float16", "bfloat16", "int8", "int4"},
        "Wrong rounded weights",
    )
    precision = {}
    for tag, r in pack["formats"].items():
        ids = r["restored"]
        require(
            len(ids) == len(set(ids)) <= pack["limit"]
            and set(ids) <= set(range(2048))
            and 1 <= len(r["trajectory"]) <= pack["limit"] + 1,
            "Bad precision subset",
        )
        result = {"channels": len(ids)}
        for option in ("raw", "selective"):
            item = r[option]
            require(
                all(0 <= i < total for i in item["broken"])
                and len(set(item["broken"])) == len(item["broken"]),
                "Broken indices",
            )
            views = {}
            for k in policy["holdout"]:
                views[k] = paired(
                    stock(k)["votes"],
                    item["views"][k],
                    read(p / f"cycle-grade-{k}.json")["truth"],
                )
            result[option] = {"broken": len(item["broken"]), "panels": views}
        precision[tag] = result
    bridge_path = p / "cycle-bridge.json"
    bridge = read(bridge_path)
    checked_weights(folder, bridge["weights"])
    require(
        bridge["policy"] == settings["policy"]
        and bridge["packed"] == (folder / bridge["weights"]["file"]).stat().st_size
        and bridge["rank"] == 3,
        "Corrupt packed file",
    )
    expected = []
    for k in [*policy["guard"], *policy["holdout"]]:
        replay = read(p / f"cycle-packed-{k}.json")
        orig = stock(k)
        require(
            replay["items"] == orig["items"] and replay["lock"] == digest(bridge_path),
            "Packing order",
        )
        if k in policy["guard"]:
            ids = policy["guard"][k]
            expected.extend(orig["votes"][i] for i in ids)
            require(
                all(replay["votes"][i] == orig["votes"][i] for i in ids),
                "Packed guard broken",
            )
        else:
            require(bridge["views"][k] == replay["votes"], "Different packed choices")
    require(
        expected == bridge["guards"]
        and bridge["broken"] == precision["int4"]["raw"]["broken"],
        "Repair disagreement",
    )
    packed_views = {
        k: paired(stock(k)["votes"], v, read(p / f"cycle-grade-{k}.json")["truth"])
        for k, v in bridge["views"].items()
    }
    singles = [
        r for values in detail["panels"].values() for r in values if r["reversed"] == 1
    ]
    hot = Counter(r["top"][0] for r in singles)
    chosen = sorted(hot, key=lambda j: (-hot[j], j))[:2]
    direct = read(p / "cycle-hotspots.json")
    require(
        direct["source"] == digest(p / "cycle-witness.json")
        and direct["checked"] == len(singles),
        "Channel check mismatch",
    )
    require(
        [v["ids"] for v in direct["variants"]] == [[chosen[0]], [chosen[1]], chosen],
        "Unexpected channels",
    )
    effects = []
    failures = []
    for variant in direct["variants"]:
        ids = variant["ids"]
        count = 0
        failures.append(set())
        affected = Counter()
        changes = {}
        require(
            set(variant["panels"]) == set(policy["guard"]) | set(policy["holdout"]),
            "Incomplete replay",
        )
        for k, votes in variant["panels"].items():
            start = stock(k)["votes"]
            require(
                len(start) == len(votes) and set(votes) <= set(range(4)),
                "Invalid channel votes",
            )
            if k in policy["guard"]:
                failures[-1].update(
                    (k, i) for i in policy["guard"][k] if votes[i] != start[i]
                )
                count += sum(votes[i] != start[i] for i in policy["guard"][k])
                for row in detail["panels"].get(k, []):
                    v = votes[row["index"]]
                    if (
                        len(ids) == 1
                        and row["reversed"] == 1
                        and row["top"][0] == ids[0]
                    ):
                        require(v == row["replacement"], "Wrong replayed channel")
                    if v != row["target"]:
                        affected[row["kind"]] += 1
            else:
                changes[k] = paired(
                    start, votes, read(p / f"cycle-grade-{k}.json")["truth"]
                )
        effects.append(
            {
                "ids": ids,
                "broken": count,
                "repairs": affected["repaired"],
                "wins": affected["retained"],
                "changes": changes,
            }
        )
    first, second, together = failures
    interaction = {
        "both_singly": len(first & second),
        "either": len(first | second),
        "combined_only": len(together - (first | second)),
        "spared": len((first | second) - together),
    }
    require(
        interaction["either"] - interaction["spared"] + interaction["combined_only"]
        == effects[-1]["broken"],
        "Set accounting",
    )
    review_result = review(folder)
    for k, row in review_result["panels"].items():
        base = row["original"]
        require(
            (base["caught"], base["false"], base["wins_flagged"])
            == (new[k]["hit"], new[k]["false"], new[k]["good_flagged"]),
            "Review mismatch",
        )
        require(
            row["learned"]["caught"]
            == base["caught"] + len(row["caught_new"]) - len(row["missed_new"]),
            "Wrong review set",
        )
    out = {
        "review": review_result,
        "witness": detail["panels"],
        "effects": effects,
        "interaction": interaction,
        "bridge": {
            "size": bridge["packed"],
            "float": bridge["raw"],
            "tested": len(expected),
            "panels": packed_views,
        },
        "precision": precision,
        "n": total,
        "older": original,
        "retained": kept,
        "repaired": recovered,
        "old": old,
        "new": new,
        "traces": traces,
        "norms": policy["relative"],
        "picked": policy["selected"],
        "cal": [
            {k: v for k, v in x.items() if k != "rounds"} for x in policy["settings"]
        ],
    }
    if verbose:
        print(
            "Full replay",
            total,
            "protected",
            kept,
            "retained",
            recovered,
            "repaired",
            original,
            "previous",
        )
        print("Development net", sum(r["gained"] - r["lost"] for r in old.values()))
        print("Fresh", new)
    return out


def run(folder, download, t5, flan):
    from pair_audit import run as parent

    require(not folder.is_relative_to(ROOT / "evidence"), "Keep the archive immutable")
    parent(folder, download, t5, flan)
    args = []
    if t5:
        args += ["--t5", t5.resolve()]
    if flan:
        args += ["--flan", flan.resolve()]
    for name, checkpoint in (
        ("cycle_inputs", "joint-input-press"),
        ("cycle_fit", "cycle-policy"),
        ("cycle_replay", "cycle-grade-press"),
        ("cycle_witness", "cycle-witness"),
        ("cycle_hotspots", "cycle-hotspots"),
        ("precision_guard", "cycle-precision"),
        ("precision_bridge", "cycle-bridge"),
        ("bridge_replay", "cycle-packed-press"),
    ):
        if not (folder / f"transform/{checkpoint}.json").exists():
            call(name + ".py", folder, *args)
    audit(folder)
