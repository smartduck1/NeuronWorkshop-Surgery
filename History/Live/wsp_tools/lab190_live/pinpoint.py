"""Isolate a reproducible Qwen regression with intervention and factorial edit probes."""

from pathlib import Path
import gzip, json, itertools, math
from live_results import audit, mark, MODES
from wsp_chaintrace import split, need


def subsets(parts):
    return [
        tuple(g)
        for n in range(len(parts) + 1)
        for g in itertools.combinations(parts, n)
    ]


def factors(parts, results):
    """Matched-context contributions. Refuse to attribute logits across different prefixes."""
    by = {tuple(r["parts"]): r for r in results}
    need(
        len(results) == len(by) == 2 ** len(parts) and set(by) == set(subsets(parts)),
        "missing combinations",
    )
    flips = [g for g, v in by.items() if v["state"] == "rival"]
    minima = [list(g) for g in flips if not any(set(t) < set(g) for t in flips)]
    restores = []
    for g in by:
        for p in g:
            prev = tuple(i for i in g if i != p)
            if by[g]["state"] == "rival" and by[prev]["state"] == "correct":
                restores.append(dict(with_edit=list(g), removed=p))
    complete = all(r["margin"] is not None for r in results)
    attribution = {}
    if complete:
        n = len(parts)
        for p in parts:
            paired = []
            for g in by:
                if p in g:
                    continue
                larger = tuple(i for i in parts if i == p or i in g)
                delta = by[larger]["margin"] - by[g]["margin"]
                paired.append((delta, delta / (n * math.comb(n - 1, len(g)))))
            attribution[p] = dict(
                mean=sum(y for _, y in paired),
                smallest=min(x for x, _ in paired),
                largest=max(x for x, _ in paired),
            )
        need(
            math.isclose(
                sum(x["mean"] for x in attribution.values()),
                by[tuple(parts)]["margin"] - by[()]["margin"],
                abs_tol=1e-6,
            ),
            "contributions do not add up",
        )
    return dict(
        first_rival_sets=minima,
        single_omissions=restores,
        attribution=attribution,
        complete=complete,
    )


def fetch(blob, key):
    matches = [x for x in blob["panels"].values() if key in x["cases"]]
    need(len(matches) == 1, "missing question")
    group = matches[0]
    item = group["cases"][key]
    sources = {
        k: next(r for r in group["groups"][k][0] if r["id"] == key) for k in MODES
    }
    return item, sources


def verify_probe(blob):
    """Recheck the included diagnostic summaries and full functions without CUDA."""
    spot = blob["source"]["pinpoint"]
    plan = spot["plan"]
    item, profiles = fetch(blob, plan["case"])
    a, b = [profiles[k] for k in plan["profiles"]]
    t = plan["token"]
    need(
        a["ok"] is True
        and b["ok"] is False
        and b["stop"] == "stop"
        and split(a["ids"], b["ids"]) == t
        and plan["watch"] == [a["ids"][t], b["ids"][t]]
        and plan["proposal"] == blob["source"]["proposal"],
        "invalid intervention target",
    )
    parts = ["MLP 32", "Attention 34", "MLP 34", "MLP 37", "MLP 38"]
    recomputed = factors(parts, spot["rows"])
    old = spot["summary"]
    for key in ("complete", "first_rival_sets", "single_omissions"):
        need(recomputed[key] == old[key], "inconsistent subset claims")
    need(
        recomputed["attribution"].keys() == old["attribution"].keys(), "unknown factors"
    )
    for key, scores in recomputed["attribution"].items():
        for k, v in scores.items():
            need(
                math.isclose(v, old["attribution"][key][k], abs_tol=1e-8),
                "inconsistent block effect",
            )
    masks = {r["profile"]: r for r in spot["rows"]}
    need(
        len(masks) == 32
        and all(
            spot["rows"][i]["profile"] == blob["source"]["masks"][name]
            for i, name in zip([0, -1], plan["profiles"])
        ),
        "wrong factorial profiles",
    )
    for row in spot["rows"]:
        v = row["token"]
        expected = (
            "correct"
            if v == a["ids"][t]
            else "rival"
            if v == b["ids"][t]
            else "earlier"
            if v is None
            else "other"
        )
        need(
            expected == row["state"] and ((v is None) == (row["margin"] is None)),
            "wrong token state",
        )
        if expected in ("correct", "rival"):
            need(
                row["margin"] * (1 if expected == "correct" else -1) >= -1e-6,
                "wrong logit sign",
            )
    for mode in ("confirmations", "extended"):
        seen = {}
        for r in spot[mode]:
            if mode == "confirmations":
                key = r["profile"]
                test = item
                ref = masks[key]
                need(
                    r["parts"] == ref["parts"]
                    and r["ids"][:t] == a["ids"][:t]
                    and r["ids"][t] == ref["token"],
                    "confirmation drift",
                )
            else:
                key = (r["id"], r["profile"])
                test, refs = fetch(blob, r["id"])
                prev = refs[r["profile"]]
                if r["same"]:
                    need(r["ids"][: len(prev["ids"])] == prev["ids"], "length drift")
            need(
                all(r[k] == v for k, v in mark(test, r["answer"], r["stop"]).items()),
                "wrong diagnostic grade",
            )
            pair = seen.setdefault(key, [])
            need(
                r["repeat"] == len(pair)
                and (not pair or (r["ids"], r["stop"]) == pair[0]),
                "unstable diagnostic",
            )
            pair.append((r["ids"], r["stop"]))
        need(all(len(v) == 2 for v in seen.values()), "missing diagnostic repeat")
    for effect in spot["effects"]:
        need(
            effect["id"] == plan["case"]
            and effect["step"] == t
            and effect["watch"] == plan["watch"],
            "wrong diagnostic case",
        )
        for v in [
            effect[k] for k in ("forced", "broken", "failed", "correct")
        ] + effect["restored"]:
            if v["correct"]:
                need(
                    mark(item, v["answer"], "stop")["ok"] is True,
                    "unverified restoration",
                )


def run(path, weights, key, out, left="base", right="donor", extend=False):
    from wsp_q4_trace import sha, save
    from repair import causal, loadrun
    from q_native import QSession, packed, indices

    blob = json.loads(gzip.decompress(Path(path).read_bytes()))
    report = audit(blob)
    need(
        report["model"] == "qwen" and sha(weights) == blob["source"]["proposal"],
        "wrong proposal",
    )
    item, ref = fetch(blob, key)
    a, b = ref[left], ref[right]
    need(
        a["ok"] is True and b["ok"] is False and b["stop"] == "stop",
        "need confirmed loss",
    )
    pos = split(a["ids"], b["ids"])
    need(
        pos is not None and pos < min(len(a["ids"]), len(b["ids"])),
        "no pair of rival tokens",
    )
    compare = (a["ids"][pos], b["ids"][pos])
    out.mkdir(parents=True, exist_ok=False)
    plan = dict(
        case=key,
        source=sha(path),
        proposal=sha(weights),
        profiles=[left, right],
        token=pos,
        watch=compare,
        extended=extend,
    )
    save(out / "plan.json", plan)
    names = {i: ("MLP " if i % 2 else "Attention ") + str(28 + i // 2) for i in indices}
    probes = []
    tests = []
    extended = []
    with QSession(out / "run") as engine:
        ops = dict(
            base=engine.weights.old,
            donor=engine.weights.new,
            proposal=engine.weights.get(weights.read_bytes()),
        )
        specs = {k: packed(v) for k, v in ops.items()}
        need(specs["proposal"] == engine.weights.load(weights), "invalid adapter")
        need(
            all(specs[k][0] == blob["source"]["masks"][k] for k in MODES),
            "profile mismatch",
        )
        # Run an ordinary complete answer on both sides, and intervene on a single token or hidden state.
        effects = causal(
            engine, {key: item}, {key: a}, {key: b}, specs[left], specs[right], False
        )
        need(len(effects) == 1, "missing intervention")
        effects[0]["profiles"] = [left, right]
        save(out / "effects.json", effects)

        def mix(g):
            return packed(
                {k: ops[right if names[k] in g else left][k] for k in indices}
            )

        def one(g, full=None):
            spec = mix(g)
            lim = a["limit"] if full is not None else pos + 1
            row = engine.run(
                item,
                spec,
                "factor" if full is None else "diagnostic.full." + str(full),
                limit=lim,
                watch=compare,
            )[0]
            need(
                row["profile"] == spec[0]
                and row["prompt_ids"] == a["prompt_ids"]
                and row["force"][0] < 0
                and row["layer"] is None,
                "probe input drift",
            )
            same = len(row["ids"]) > pos and row["ids"][:pos] == a["ids"][:pos]
            token = row["ids"][pos] if same else None
            if same:
                s = row["scores"][pos]["watched"]
                margin = float(s[0] - s[1])
                need(math.isfinite(margin), "nonfinite score")
            else:
                margin = None
            state = (
                "correct"
                if token == compare[0]
                else "rival"
                if token == compare[1]
                else "other"
                if same
                else "earlier"
            )
            data = dict(
                parts=list(g), state=state, token=token, margin=margin, profile=spec[0]
            )
            if full is not None:
                score = mark(item, row["answer"], row["stop"])
                data.update(
                    answer=row["answer"],
                    ids=row["ids"],
                    stop=row["stop"],
                    repeat=full,
                    **score,
                )
            return data

        keys = list(names.values())
        for g in subsets(keys):
            obs = one(g)
            if len(g) in (0, len(keys)):
                need(obs["state"] == ("rival" if g else "correct"), "endpoint mismatch")
            probes.append(obs)
            print("combination", len(probes), obs["state"], obs["margin"], flush=True)
        attribution = factors(keys, probes)
        save(out / "combinations.json", dict(rows=probes, summary=attribution))
        # Confirm the smallest implicated set and the closest measured repair to the full failed edit.
        broken = [
            r for r in probes if r["state"] == "rival" and len(r["parts"]) < len(keys)
        ]
        fixed = [r for r in probes if r["state"] == "correct" and r["parts"]]
        validate = []
        if broken:
            validate.append(min(broken, key=lambda r: (len(r["parts"]), r["margin"])))
        if fixed:
            validate.append(min(fixed, key=lambda r: (-len(r["parts"]), -r["margin"])))
        for j in range(2):
            for v in validate[:: 1 if j == 0 else -1]:
                trial = one(v["parts"], j)
                need(trial["state"] == v["state"], "prefix drift")
                if j:
                    earlier = next(t for t in tests if t["parts"] == trial["parts"])
                    need(
                        earlier["ids"] == trial["ids"]
                        and earlier["stop"] == trial["stop"],
                        "unstable confirmation",
                    )
                tests.append(trial)
                print(
                    "complete",
                    j,
                    trial["parts"],
                    trial["ok"],
                    trial.get("passed"),
                    flush=True,
                )
        save(out / "confirmations.json", tests)
        if extend:
            pending = [
                (k, case)
                for panel in blob["panels"].values()
                for k, case in panel["cases"].items()
                if any(
                    z["id"] == k and z["stop"] == "length"
                    for phases in panel["groups"].values()
                    for z in phases[0]
                )
            ]
            for j in range(2):
                for k, case in pending[:: 1 if not j else -1]:
                    _, old = fetch(blob, k)
                    for name in MODES[:: 1 if not j else -1]:
                        base = old[name]
                        need(base["limit"] < 128, "cannot extend")
                        r = engine.run(
                            case, specs[name], f"extended.{name}.{j}", limit=128
                        )[0]
                        same = (
                            r["prompt_ids"] == base["prompt_ids"]
                            and r["ids"][: len(base["ids"])] == base["ids"]
                        )
                        if base["stop"] == "stop":
                            same = (
                                same and r["stop"] == "stop" and r["ids"] == base["ids"]
                            )
                        if j:
                            before = next(
                                v
                                for v in extended
                                if v["profile"] == name and v["id"] == k
                            )
                            same = (
                                same
                                and before["ids"] == r["ids"]
                                and before["stop"] == r["stop"]
                            )
                        extended.append(
                            dict(
                                id=k,
                                profile=name,
                                repeat=j,
                                same=same,
                                stop=r["stop"],
                                answer=r["answer"],
                                ids=r["ids"],
                                **mark(case, r["answer"], r["stop"]),
                            )
                        )
                        print(
                            "extended", j, k, name, same, r["stop"], r["ok"], flush=True
                        )
    count = len(loadrun(out / "run"))
    need(
        count
        == len(probes) + len(tests) + len(extended) + 4 + len(effects[0]["restored"]),
        "probe count",
    )
    save(
        out / "report.json",
        dict(
            plan=plan,
            effects=effects,
            rows=probes,
            summary=attribution,
            confirmations=tests,
            extended=extended,
            receipt=sha(out / "run/complete.json"),
        ),
    )
    print("Probes", count, "all prefixes matched", attribution["complete"])
