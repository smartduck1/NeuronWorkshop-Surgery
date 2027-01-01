"""Replay the transformer experiments or check the packaged numerical evidence entirely offline."""

from __future__ import annotations

import math
from hashlib import sha256
from statistics import median
from struct import pack

from edit_planner import decompose, plan, portfolio
from research import ROOT, call, digest, read, require
from verdict import joined, metrics


def run(folder, download=False, t5=None, flan=None):
    if folder.is_relative_to(ROOT / "evidence"):
        raise ValueError("Use a separate experiment directory")
    stages = [
        ("deep_data", "external/future"),
        ("deep_fit", "transform/fit"),
        ("deep_bench", "transform/flan-after"),
        ("deep_predict", "transform/future-actual"),
        ("sweep_validate", "transform/future-sweep"),
        ("depth_probes", "external/reserve-probes"),
        ("lexical_check", "external/future-lexical"),
        ("switch_forecast", "transform/sealed"),
        ("deep_grade", "transform/outcome"),
        ("transfer_probe", "external/future-internal"),
        ("third_trial", "transform/future-forecast"),
        ("continuation_inputs", "transform/byte-fresh-inputs"),
        ("prefix_risk", "transform/byte-forecast"),
        ("last_grade", "transform/byte-scored"),
        ("prospective", "transform/search-forecast"),
        ("check_search", "transform/search-scored"),
        ("replicate", "transform/replication-scored"),
    ]
    args = ["--download"] if download else []
    if t5:
        args += ["--t5", t5.resolve()]
    if flan:
        args += ["--flan", flan.resolve()]
    for name, key in stages:
        if (folder / (key + ".json")).exists() and (
            name != "continuation_inputs"
            or (folder / "transform/cache/fresh-actual.safetensors").is_file()
        ):
            continue
        print("Starting", name, flush=True)
        call(name + ".py", folder, *args)
    audit(folder)


def vote_hash(v):
    return sha256(pack("<" + "q" * len(v), *v)).hexdigest()


def verify_hashes(folder, files):
    for k, h in files.items():
        path = folder / ("transform" if k.endswith("-preview.json") else "external") / k
        require(
            path.resolve().is_relative_to(folder.resolve()) and digest(path) == h,
            "Different evidence at " + k,
        )


def checked_weights(folder, item):
    path = folder / item["file"]
    require(
        path.resolve().is_relative_to(folder.resolve())
        and digest(path) == item["sha256"],
        "Weight digest mismatch",
    )


def close(x, y):
    # Allow different float summation implementations across Python versions.
    if isinstance(y, dict):
        return x.keys() == y.keys() and all(close(x[k], v) for k, v in y.items())
    if isinstance(y, list):
        return len(x) == len(y) and all(close(a, b) for a, b in zip(x, y, strict=True))
    return (
        math.isclose(x, y, abs_tol=1e-8, rel_tol=1e-10)
        if isinstance(y, float)
        else x == y
    )


def bench(p, k):
    a = read(p / f"{k}-before.json")
    b = read(p / f"{k}-after.json")
    require(
        b["lock"] == digest(p / f"{k}-before.json") and len(a["edits"]) == 12,
        "Bad timing ledger",
    )
    by = {}
    for q, v in zip(a["edits"], b["records"], strict=True):
        require(
            q["pre"] == v["post"] and not v["mismatches"] and v["maxerr"] < 1e-4,
            "Transformer mismatch",
        )
        by.setdefault(q["kind"], []).append(median(v["full"]) / median(v["cached"]))
    return {
        "capture": b["cache_ms"],
        "depth": a["depth"],
        "positions": len(a["edits"]) * a["tokens"],
        "speed": {k: median(v) for k, v in by.items()},
        "maxerr": max(r["maxerr"] for r in b["records"]),
    }


def topics(folder, keys, early):
    p = folder / "transform"
    lock = p / ("sealed.json" if early else "last-seal.json")
    sealed = read(lock)
    name = "policy" if early else "second-policy"
    settings = read(p / f"{name}.json")
    policy = settings["policy"]
    verify_hashes(folder, settings["source" if early else "sources"])
    if early:
        require(sealed["policy"] == digest(p / "policy.json"), "Changed policy")
    else:
        for key, h in sealed.items():
            require(digest(p / f"{key}.json") == h, "Invalid graded file")
        require(
            settings["policy_v1"] == digest(p / "policy.json"), "First rule changed"
        )
    forecasts = []
    scores = []
    for k in keys:
        a = read(p / f"{k}-forecast.json")
        require(a["policy"] == digest(p / f"{name}.json"), "Forecast config mismatch")
        if early:
            require(sealed["plans"][k] == digest(p / f"{k}-forecast.json"), "Bad panel")
        verify_hashes(folder, a["inputs"])
        z = read(p / f"{k}-preview.json")
        require(
            z["plan"] == digest(p / "fit.json") and z["items"] == a["items"],
            "Different subject",
        )
        for stage, key in [("actual", "endpoints"), ("sweep", "results")]:
            info = read(p / f"{k}-{stage}.json")
            require(info["lock"] == digest(p / f"{k}-preview.json"), "Unchecked scores")
            require(
                set(info[key])
                == ({"base", "full"} if stage == "actual" else set(a["edits"])),
                "Missing plan",
            )
            for label, v in info[key].items():
                require(
                    not v["mismatch"]
                    and v["votes"] == z["votes"][label]
                    and v["maxerr"] < 1e-3,
                    "Wrong votes",
                )
        r = read(p / f"{k}-scored.json")
        require(r["lock"] == digest(lock), "Labels used on another plan")
        s = r["scores"]
        require(
            s["n"] == len(a["before"]) and vote_hash(a["before"]) == z["votes"]["base"],
            "Wrong panel size or baseline",
        )
        for key, e in a["edits"].items():
            b = a["before"].copy()
            for i, v in zip(e["ix"], e["new"], strict=True):
                require(b[i] != v and 0 <= i < len(b), "Not a switch")
                b[i] = v
            require(
                vote_hash(b) == z["votes"][key] and e["ix"] == sorted(set(e["ix"])),
                "Vote mismatch",
            )
            m = s["edits"][key]
            y = m["truth"]
            require(
                [y.count(j) for j in range(3)] == [m["other"], m["loss"], m["gain"]]
                and len(y) == len(e["ix"])
                and m["net"] == m["gain"] - m["loss"]
                and m["right"] == s["base"] + m["net"],
                "Count mismatch",
            )
            require(
                close(
                    m["methods"],
                    {label: metrics(q, y, policy) for label, q in e["prob"].items()},
                ),
                "Inconsistent risk ranks",
            )
        forecasts.append(a)
        scores.append(s)
    out = joined(forecasts, scores, policy)
    if early:
        require(close(out, read(p / "outcome.json")["results"]), "Totals mismatch")
    pair = [
        (p, t)
        for a, s in zip(forecasts, scores, strict=True)
        for p, t in zip(
            a["edits"]["full"]["prob"]["all"], s["edits"]["full"]["truth"], strict=True
        )
        if p[2] >= p[1]
    ]
    out["kept"] = [sum(t == k for _, t in pair) for k in range(3)]
    return out


def character(p):
    b = read(p / "byte-forecast.json")
    r = read(p / "byte-scored.json")
    settings = read(p / "byte-policy.json")
    for k, h in settings["sources"].items():
        require(digest(p / f"byte-{k}-inputs.json") == h, "Character source changed")
    require(
        r["lock"] == digest(p / "last-seal.json")
        and b["lock"] == digest(p / "byte-policy.json"),
        "Character lock mismatch",
    )
    y = r["truth"]
    require(
        len(y) == len(b["pos"])
        and all(x != z for x, z in zip(b["old"], b["new"], strict=True))
        and b["prefixes"] == read(p / "byte-fresh-inputs.json")["x"],
        "Wrong character inputs",
    )
    require(
        close(
            r["methods"],
            {k: metrics(t, y, settings["settings"]) for k, t in b["prob"].items()},
        ),
        "Wrong character forecasts",
    )
    # Group the repeated checkpoints by context to avoid presenting them as independent samples.
    distinct = len(set(b["pos"]))
    unique_losses = len({pos for pos, t in zip(b["pos"], y, strict=True) if t == 1})
    n = math.ceil(len(y) * settings["settings"]["budget"])
    detected = {}
    for k, q in b["prob"].items():
        order = sorted(range(len(y)), key=lambda i: -q[i][1])[:n]
        detected[k] = len({b["pos"][i] for i in order if y[i] == 1})
    return {
        "distinct": distinct,
        "unique_losses": unique_losses,
        "detected": detected,
        "truth": [y.count(k) for k in range(3)],
        "methods": r["methods"],
        "counts": settings["counts"],
    }


def search(p):
    cfg = read(p / "search-policy.json")
    guess = read(p / "search-forecast.json")
    actual = read(p / "search-actual.json")
    result = read(p / "search-scored.json")
    for key, item in (("policy", guess), ("forecast", actual), ("actual", result)):
        require(item["lock"] == digest(p / f"search-{key}.json"), "Broken trial chain")
    require(
        cfg["fit"] == digest(p / "fit.json")
        and cfg["parent_policy"] == digest(p / "second-policy.json"),
        "Wrong proposal model",
    )
    checked_weights(p.parent, cfg["weights"])
    v = guess["votes"]
    y = result["truth"]
    require(
        set(v) == set(cfg["plans"]) == set(actual["results"])
        and len(v) == 56
        and len(y) == 1536,
        "Wrong candidate list",
    )
    for k, z in v.items():
        require(actual["results"][k]["votes"] == vote_hash(z), "Wrong candidate votes")
    for record, x in (
        (guess, guess["belief"]),
        (result, [[int(k == t) for k in range(4)] for t in y]),
    ):
        computed = plan(v, x)
        require(
            all(close(record[k], t) for k, t in computed.items()),
            "Bad selection record",
        )
    base = sum(a == b for a, b in zip(v["mask00"], y, strict=True))
    normal = [i for i, t in enumerate(y) if t == v["mask31"][i] != v["mask00"][i]]
    rows = {}
    scores = result["scores"]
    for k, t in guess["scores"].items():
        wins = sum(v[k][i] == y[i] for i in normal)
        rank = 1 + sum(r["net"] > scores[k]["net"] for r in scores.values())
        rows[k] = {
            "predicted": t,
            "observed": scores[k],
            "retained": wins,
            "rank": rank,
            "scales": cfg["plans"][k],
        }
    return {
        "n": len(y),
        "base": base,
        "choices": guess["choices"],
        "best": result["choices"],
        "keys": cfg["keys"],
        "estimated": guess["effects"],
        "actual": result["effects"],
        "rows": rows,
        "alerts": switches(v, guess["belief"], y),
    }


def switches(votes, belief, truth):
    out = {}
    for k, after in votes.items():
        q = []
        target = []
        for a, b, p, t in zip(votes["mask00"], after, belief, truth, strict=True):
            if a == b:
                continue
            q.append([max(0.0, 1 - p[a] - p[b]), p[a], p[b]])
            target.append(1 if a == t else 2 if b == t else 0)
        if target:
            out[k] = metrics(q, target, {"minimum": 0.8, "budget": 0.2})
    return out


def replication(p):
    a = read(p / "replication-forecast.json")
    s = read(p / "replication-scored.json")
    require(
        a["lock"] == digest(p / "search-forecast.json")
        and s["lock"] == digest(p / "replication-forecast.json"),
        "Wrong replication seal",
    )
    y = s["truth"]
    require(
        s["actual"] == a["votes"] and len(y) == 301, "Replication changed decisions"
    )
    require(
        close(a["scores"], portfolio(a["votes"], a["belief"]))
        and close(
            s["scores"],
            portfolio(s["actual"], [[int(k == t) for k in range(4)] for t in y]),
        ),
        "Inconsistent replication",
    )
    return {
        "n": len(y),
        "base": sum(b == t for b, t in zip(s["actual"]["mask00"], y, strict=True)),
        "guesses": a["scores"],
        "scores": s["scores"],
    }


def trace_item(folder, index):
    p = folder / "transform"
    a = read(p / "search-forecast.json")
    s = read(p / "search-scored.json")
    require(0 <= index < len(s["truth"]), "Use zero-based headline indices 0 to 1535")
    votes = {k: [v[index]] for k, v in a["votes"].items() if k.startswith("mask")}
    y = s["truth"][index]
    q = a["belief"][index]
    predicted = portfolio(votes, [q])
    observed = portfolio(votes, [[int(j == y) for j in range(4)]])
    return {
        "row": index,
        "classes": ["world", "sports", "business", "technology"],
        "belief": q,
        "answer": y,
        "masks": [v[0] for v in votes.values()],
        "keys": read(p / "search-policy.json")["keys"],
        "estimated": decompose(predicted),
        "actual": decompose(observed),
        "alternatives": {k: a["votes"][k][index] for k in a["choices"].values()},
    }


def examples(folder):
    p = folder / "transform"
    g = read(p / "search-forecast.json")
    s = read(p / "search-scored.json")
    out = []
    for i, t in enumerate(s["truth"]):
        a = g["votes"]["mask00"][i]
        b = g["votes"]["mask31"][i]
        if t == a and b != t:
            out.append(trace_item(folder, i))
    return sorted(out, key=lambda r: -r["belief"][r["answer"]])


def summarize(folder):
    p = folder / "transform"
    fit = read(p / "fit.json")
    for k in ("parent", "change"):
        checked_weights(folder, fit[k]["weights"])
    checked_weights(folder, read(folder / "external/risk-probes.json")["probes"])
    return {
        "bench": {k: bench(p, k) for k in ("small", "flan")},
        "first": topics(folder, ["blind", "reserve"], True),
        "last": topics(folder, ["future"], False),
        "lexical": read(p / "future-scored.json")["standalone"],
        "chars": character(p),
        "search": search(p),
        "replication": replication(p),
    }


def audit(folder):
    x = summarize(folder)
    for k, v in x["bench"].items():
        print(k, v)
    for k in ("first", "last"):
        print(k, x[k]["plans"]["full"], "kept", x[k]["kept"])
    c = x["chars"]
    print(
        "Character losses",
        c["unique_losses"],
        "unique contexts",
        c["distinct"],
        "flagged",
        c["detected"],
    )
    s = x["search"]
    print(
        "Search base",
        s["base"],
        "selected",
        s["choices"],
        "best after reveal",
        s["best"],
    )
    for k in dict.fromkeys(["mask31", *s["choices"].values()]):
        print(k, "retained", s["rows"][k]["retained"], "rank", s["rows"][k]["rank"])
