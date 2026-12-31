"""Summarize same-prefix intervention evidence. Exclude truncated, teacher-forced and changed-prefix comparisons."""

from pathlib import Path
import argparse, json, math, hashlib
from .wsp_chaintrace import need, split, digest, retain


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
        return h.hexdigest()


def rows(path):
    proof = read(path / "complete.json")
    need(
        proof["log"] == sha(path / "engine.log") and proof["rows"] == sha(path / "trials.jsonl"),
        "evidence changed",
    )
    samples = [json.loads(row) for row in (path / "trials.jsonl").read_bytes().splitlines()]
    need(proof["requests"] == len(samples), "incomplete run")
    return samples


def changed(mask, j):
    return mask[:j] + ("0" if mask[j] == "1" else "1") + mask[j + 1 :]


def analyze(screen):
    """Signed margin toward the token produced by the successful path, in two different weight backgrounds."""
    ids = screen["ids"]
    labels = screen["active"]
    need(screen["rows"],"no switch measurements")
    size=len(screen["rows"][0]["mask"])
    # Old coda evidence used a fixed interleaved order. New screens record it explicitly.
    labels_all=screen.get("order")
    if labels_all is None:
        legacy=[g+str(i) for i in range(28,40)for g in "amo"]
        labels_all=legacy if size==36 and set(labels)<=set(legacy) else labels
    need(labels_all and len(set(labels_all))==len(labels_all)==size and
         all(type(x)is str and x for x in labels_all),"Supply the complete switch order")
    need(
        ids and len(set(ids)) == len(ids) and len(set(labels)) == len(labels),
        "empty or repeated factor",
    )
    bank = {v["mask"]: v for v in screen["rows"]}
    zero = "0" * size
    full = "".join("1" if k in labels else "0" for k in labels_all)
    need(
        len(labels) == full.count("1") and len(bank) == len(screen["rows"]),
        "invalid experiment",
    )
    for k, v in bank.items():
        need(
            len(k) == size
            and set(k) <= set("01")
            and len(v["margins"]) == len(ids) == len(v["choices"]),
            "missing evidence",
        )
        need(all(x is None or math.isfinite(x) for x in v["margins"]), "nonfinite")

    def effect(a, b, i):
        need(a in bank and b in bank, "Missing paired intervention")
        left = bank[a]["margins"][i]
        right = bank[b]["margins"][i]
        if left is None or right is None:
            return None
        return dict(
            delta=right - left,
            flip=bank[a]["choices"][i] != bank[b]["choices"][i],
            before=left,
            after=right,
        )

    by_group = []
    for label in labels:
        j = labels_all.index(label)
        impacts = {}
        for i, key in enumerate(ids):
            first = effect(zero, changed(zero, j), i)
            last = effect(changed(full, j), full, i)
            if not first or not last:
                state = "prefix changed"
            elif min(first["delta"], last["delta"]) > 0:
                state = "helps"
            elif max(first["delta"], last["delta"]) < 0:
                state = "hurts"
            elif first["delta"] * last["delta"] < 0:
                state = "sign reversal"
            else:
                state = "inconclusive"
            impacts[key] = dict(alone=first, in_context=last, state=state)
        by_group.append(dict(label=label, cases=impacts))
    return by_group


def location(arc):
    noise = [row["max_noise"] for row in arc["prefix_flow"]]
    definite = all(x == 0 for x in noise)
    observations = [
        (s["step"], s["first_observed"])
        for s in arc["prefix_flow"]
        if s["first_observed"] is not None
    ]
    need(observations, "no measurable state change")
    return dict(
        first=observations[0],
        fork_step=arc["slot"],
        fork_entry=arc["prefix_flow"][-1]["first_observed"],
        clean_control=definite,
        successful_token_forced_on_failed_run=next(
            row["ok"]
            for row in arc["forced"]
            if row["base"] == ("after" if arc["before"]["ok"] else "before")
        ),
        forced_matches_donor=all(v["identical_to_donor"] for v in arc["forced"]),
    )


def audit(path):
    allrows = rows(path)
    search = read(path / "search.json")
    screen = read(path / "screen.json")
    need(
        search["ids"] == screen["ids"]
        and screen["rows"] == search["probes"][: len(screen["rows"])],
        "screen drift",
    )
    need(screen["rows"],"no screening data")
    zero="0"*len(screen["rows"][0]["mask"])
    limit=screen.get("limit",48)
    need(type(limit)is int and limit>0,"Invalid token limit")
    origins = {}
    calls = {}
    probes = {}
    repeat = {}
    for row in allrows:
        k = row["id"]
        tag = row["tag"]
        mask = row["mask"]
        if tag in ("direct", "decode_candidate", "reverse_candidate"):
            need(
                row["free"] is True
                and row["force"][0] == -1
                and row["layer"] is None
                and row["limit"] == limit
                and all(
                    s["preferred"] == s["emitted"] == t
                    for s, t in zip(row["scores"], row["ids"], strict=True)
                ),
                "non-free answer",
            )
            target = {
                "direct": origins,
                "decode_candidate": calls,
                "reverse_candidate": repeat,
            }[tag].setdefault(mask, {})
            need(k not in target, "duplicate outcome")
            target[k] = row
        elif tag == "weight_probe":
            need(
                row["force"][0] == -1 and row["layer"] is None and (mask, k) not in probes,
                "invalid score probe",
            )
            probes[mask, k] = row
    need(len(origins) == 2 and zero in origins, "invalid controls")
    left = origins[zero]
    right = next(d for mask, d in origins.items() if "1" in mask)
    need(set(left) == set(right), "missing endpoint")
    focus = {k for k, v in left.items() if v["ok"] != right[k]["ok"]}
    need(focus == set(screen["ids"]), "incomplete split coverage")
    arcs = {}
    summary = {}
    for k in screen["ids"]:
        need(k.replace("_", "").isalnum(), "case key")
        arc = read(path / ("fork-" + k + ".json"))
        i = split(left[k]["ids"], right[k]["ids"])
        need(
            i == arc["slot"]
            and arc["id"] == k
            and left[k]["prompt_ids"] == right[k]["prompt_ids"]
            and arc["watch"] == [left[k]["ids"][i], right[k]["ids"][i]],
            "bad fork",
        )
        winner = (left[k] if left[k]["ok"] else right[k])["ids"][i]
        need(arc["goal"] == winner and len(arc["prefix_flow"]) == i + 1, "wrong target")
        forced = [z for z in allrows if z["id"] == k and z["tag"] == "inject_once"]
        need(len(forced) == 2, "missing causal direction")
        for row, counter in zip(forced, arc["forced"], strict=True):
            need(
                not row["free"]
                and row["ids"] == counter["ids"]
                and row["force"][0] == i
                and row["ok"] == counter["ok"]
                and row["ids"][:i] == left[k]["ids"][:i]
                and row["scores"][i]["preferred"] != row["ids"][i],
                "invalid fork intervention",
            )
        for event in arc["layers"]:
            if "next" not in event:
                continue
            layer = [event["pass_index"], event["layer"], event["stage"]]
            changes = [
                z
                for z in allrows
                if z["id"] == k and z["tag"] == "restore_hidden" and z["layer"] == layer
            ]
            need(
                len(changes) == 1
                and changes[0]["ids"][i] == event["next"]
                and changes[0]["ids"][:i] == left[k]["ids"][:i]
                and not changes[0]["free"],
                "bad patch",
            )
            m, n = changes[0]["scores"][i]["watched"]
            need(math.isclose(m - n, event["gap"], abs_tol=1e-8), "patch score")
        arcs[k] = arc
        summary[k] = location(arc)
    for variant in search["probes"]:
        for j, k in enumerate(search["ids"]):
            probe = probes[variant["mask"], k]
            arc = arcs[k]
            i = arc["slot"]
            need(
                probe["prompt_ids"] == left[k]["prompt_ids"] and probe["watch"] == arc["watch"],
                "score identity",
            )
            if len(probe["ids"]) <= i or probe["ids"][:i] != left[k]["ids"][:i]:
                need(
                    variant["margins"][j] is None and variant["choices"][j] is None,
                    "invalid prefix counted",
                )
            else:
                a, b = probe["scores"][i]["watched"]
                margin = a - b if arc["goal"] == arc["watch"][0] else b - a
                need(
                    variant["choices"][j] == probe["ids"][i]
                    and math.isclose(margin, variant["margins"][j], abs_tol=1e-8),
                    "margin drift",
                )

    def grades(d):
        return {k: v["ok"] for k, v in d.items()}

    requirements = [grades(left), grades(right)]
    chosen = search["selected"]
    need(
        chosen in calls and set(repeat) == {chosen} and set(repeat[chosen]) == set(left),
        "incomplete repeat",
    )
    table = []
    for candidate in search["decoded"]:
        mask = candidate["mask"]
        actual = calls[mask]
        for k, v in actual.items():
            need(
                v["prompt_ids"] == left[k]["prompt_ids"]
                and v["ids"] == candidate["rows"][k]["ids"]
                and v["ok"] == candidate["rows"][k]["ok"],
                "unmatched decode",
            )
            if mask == chosen:
                rep = repeat[mask][k]
                need(
                    all(rep[f] == v[f] for f in ["prompt_ids", "ids", "answer", "stop", "ok"]),
                    "unstable repeat",
                )
        table.append(
            dict(
                mask=mask,
                recipe=candidate["recipe"],
                **retain(requirements, grades(actual)),
            )
        )
    result = dict(
        evidence=digest(allrows),
        requests=len(allrows),
        factorial=len(screen["rows"]),
        masks=len(search["probes"]),
        locations=summary,
        impacts=analyze(screen),
        selected=chosen,
        candidates=table,
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("experiment", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    report = audit(args.experiment)
    with args.output.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
