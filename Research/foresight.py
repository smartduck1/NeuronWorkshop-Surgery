"""Offline preflight ledger, model reconstruction and end-to-end reproduction commands."""

import json
from statistics import median

from recovery import locked, total, validate_files
from research import ROOT, SEEDS, call, digest, read, require

STAGES = [
    ("observations", "observed-books3"),
    ("witness", "observed-development"),
    ("anticipate", "263/full"),
    ("risk", "retrospective"),
    ("unseen", "webtext"),
    ("focus", "focus-webtext"),
    ("closed_loop", "closure"),
    ("bench_preview", "cascade"),
    ("agreement", "agree-webtext"),
    ("verify_joint", "joint-closure"),
]
SEEDSET = {str(s) for s in SEEDS}


def run(folder, download=False):
    if not (folder / "feedback/fresh.json").exists():
        from recovery import run as earlier

        earlier(folder, download)
    for name, key in STAGES:
        if not (folder / "forecast" / (key + ".json")).exists():
            print("Running", name, flush=True)
            call(
                name + ".py",
                folder,
                *(
                    ["--download"]
                    if download and name in ("unseen", "focus", "agreement")
                    else []
                ),
            )
    audit(folder, True)


def sums(table, fields):
    return {k: sum(r[k] for r in table) for k in fields}


def checked_ranking(r):
    require(r["losses"] + r["wins"] <= r["n"], "Invalid risk sample")
    for v in r["scores"].values():
        require(
            v["found"] + v["discarded"] + v["other"] == v["review"]
            and v["review"] <= r["n"]
            and 0 <= v["found"] <= r["losses"]
            and 0 <= v["discarded"] <= r["wins"],
            "Inconsistent alarms",
        )
    return r


def summarize(folder, live=False):
    p = folder / "forecast"

    def sha(k):
        return digest(p / (k + ".json"))

    def get(k):
        return read(p / (k + ".json"))

    confirmed, pre = locked(p, "confirmed", "before")
    require(
        set(pre["plans"]) == set(confirmed["records"]) == SEEDSET,
        "Forecast seed coverage",
    )
    require(
        all(sha("observed-" + name) == v for name, v in pre["panels"].items()),
        "Stale measurements",
    )
    require(
        set(pre["panels"]) == {"late", "early", "books0", "books1", "books2", "books3"},
        "Missing familiar panel",
    )
    selected = get("selective")
    closure, focus = locked(p, "closure", "selective-lock")
    require(
        focus["plan"] == sha("selective")
        and focus["control"] == sha("confirmed")
        and focus["risk"] == sha("risk"),
        "Wrong intervention family",
    )
    require(set(closure["scores"]) == set(pre["panels"]), "Incomplete replay")
    trace = []
    rows = []
    overview = []
    experiments = 0
    displaced = 0
    final_group = []
    for s in map(str, SEEDS):
        plan = pre["plans"][s]
        trials = plan["edits"]
        saved = confirmed["records"][s]
        require(
            saved["batches"] == [1, 31, 1024]
            and saved["decisions"] == [v["predictions"] for v in trials],
            "Preview mismatch",
        )
        require(
            plan["parent"] == read(folder / "feedback/lock.json")["models"][s],
            "Different source weights",
        )
        experiments += len(trials)
        joint, naive = trials[:2]
        displaced += naive["forecast"]["dropped"]
        traces = plan["cases"]
        full, _ = locked(p, s + "/full", "confirmed")
        require(set(full["scores"]) == set(pre["panels"]), "Incomplete replay")
        direct = full["scores"]
        rows.extend(direct.values())
        allrows = total(list(direct.values()))
        for name, r in direct.items():
            q = closure["scores"][name][s]
            require(
                q["required"] == q["protected"] == r["required"]
                and q["n"] == r["n"]
                and q["wins_retained"] == r["old_wins"]
                and q["recovered"] == r["old_losses"],
                "Selective replay lost a decision",
            )
        for prediction in (joint["forecast"], selected["records"][s]["score"]):
            require(
                prediction["missed"] == prediction["dropped"] == 0
                and prediction["kept"] == allrows["old_wins"]
                and prediction["fixed"] == allrows["old_losses"],
                "Preflight accounting",
            )
        obs = direct["late"]
        require(
            len(traces) == obs["old_losses"]
            and all(
                t["after"] == t["target"]
                and t["revert_restores"]
                and t["path"][0] == t["target"]
                and t["path"][-1] != t["target"]
                and t["first"]
                == next(j for j, k in enumerate(t["path"]) if k != t["target"])
                and sum(h for _, h in t["delta"]) >= t["needed"] - 1e-5
                for t in traces
            ),
            "Invalid trace or contribution",
        )
        final_group.append(obs)
        trace.extend(traces)
        selective = selected["records"][s]
        overview.append(
            {
                "seed": int(s),
                "wins": obs["wins_retained"],
                "fixed": obs["recovered"],
                "parameters": len(joint["patch"]),
                "naive": naive["forecast"]["dropped"],
                "plans": len(trials),
                "selective_weights": len(selective["patch"]),
                "units": len(selective["classes"]),
            }
        )
    last = total(final_group)
    history = total(rows)
    require(
        last["recovered"] == 27
        and last["wins_retained"] == 1756
        and history["n"] == 910535
        and not history["missed"],
        "Incomplete closure",
    )
    public = get("holdout")
    require(
        all(sha(k) == v for k, v in public["links"].items()), "Changed preregistration"
    )
    fresh = {}
    for tag in ("state_union", "webtext"):
        a, b = locked(p, tag, tag + "-pre")
        require(
            b["protocol"] == sha("holdout") and set(a["scores"]) == SEEDSET,
            "Incomplete new panel",
        )
        for s, t in a["scores"].items():
            f = b["forecast"][s]
            require(
                t["digest"] == f["forecast"]
                and t["vs_previous"]["changed"] == f["edit_changes"],
                "Inconsistent prediction",
            )
            require(
                all(
                    sum(e[k] for e in t["documents"].values()) == t["post"][k]
                    for k in ("n", "wins", "losses")
                ),
                "Invalid document scores",
            )
        whole = total([e["post"] for e in a["scores"].values()])
        forecast = checked_ranking(a["review"])
        require(
            whole["losses"] == forecast["losses"] and whole["wins"] == forecast["wins"],
            "Inconsistent ranking panel",
        )
        fresh[tag] = {
            "documents": len(a["parts"]),
            "total": whole,
            "direct": sums(
                [r["vs_previous"] for r in a["scores"].values()],
                ["changed", "wins", "losses"],
            ),
            "ranking": forecast,
        }
    extra = {}
    for tag in ("reviews", "state_union", "webtext"):
        k = "focus-" + tag
        a = get(k)
        b = get(k + "-pre")
        require(
            a["pre"] == sha(k + "-pre")
            and b["lock"] == sha("selective-lock")
            and set(a["scores"]) == SEEDSET,
            "Bad selective lock",
        )
        require(
            all(
                t["after"] == b["predictions"][s]["hash"]
                and t["primary"]["changed"] == b["predictions"][s]["from_previous"]
                for s, t in a["scores"].items()
            ),
            "Bad selective forecast",
        )
        extra[tag] = {
            name: sums(
                [t[name] for t in a["scores"].values()],
                ["n", "gained", "lost", "changed"],
            )
            for name in ("primary", "simple", "reader")
        }
        extra[tag].update(documents=b["docs"], ranking=checked_ranking(a["review"]))
        if tag in fresh:
            r = fresh[tag]["direct"]
            simple = extra[tag]["simple"]
            require(
                [r["wins"], r["losses"], r["changed"]]
                == [simple["gained"], simple["lost"], simple["changed"]],
                "Changed comparator",
            )
    bench, cfg = locked(p, "cascade", "cascade-lock")
    require(
        len(bench["rows"]) == 108
        and [r["hash"] for r in bench["rows"]] == cfg["forecasts"],
        "Cascade mismatches",
    )
    perf = sums(
        bench["rows"],
        ["loss", "gain", "changed", "disagree", "linear_disagree", "missed", "false"],
    )
    perf.update(
        n=bench["count"] * len(bench["rows"]),
        direct=median(bench["milliseconds"]["forward"]),
        cached=median(bench["milliseconds"]["cached"]),
        setup=bench["milliseconds"]["cache_setup"],
    )
    retro, _ = locked(p, "retrospective", "risk")
    if live:
        for f in p.rglob("*.json"):
            if f.name not in {"cascade.json", "cascade-lock.json"}:
                validate_files(folder, read(f))
    else:
        samples = read(ROOT / "sample/models.json")
        require(
            confirmed["records"]["157"]["checkpoint"]["sha256"]
            == samples["direct"]["sha256"]
            and focus["models"]["157"]["sha256"] == samples["selective"]["sha256"],
            "Missing demonstration checkpoints",
        )
        for s in SEEDSET:
            require(
                digest(
                    ROOT
                    / "sample"
                    / (
                        "revised.safetensors"
                        if s == "157"
                        else f"prior-{s}.safetensors"
                    )
                )
                == pre["plans"][s]["parent"]["sha256"],
                "Invalid parent",
            )
    joint = check_agreement(p)
    if not live:
        require(
            digest(ROOT / "sample/witness.safetensors")
            == get("witness")["checkpoint"]["sha256"],
            "Wrong witness weights",
        )
        require(
            read(ROOT / "sample/models.json")["agreement"]["sha256"]
            == get("agree-lock")["models"]["157"]["sha256"],
            "Wrong joint model",
        )
    return {
        "agreement": joint,
        "prior": history,
        "late": last,
        "cases": trace,
        "plans": experiments,
        "naive": displaced,
        "seeds": overview,
        "fresh": fresh,
        "extra": extra,
        "cascade": perf,
        "retro": checked_ranking(retro["summary"]),
    }


def audit(folder, live=False):
    d = summarize(folder, live)
    print(
        "Verified edit plans",
        d["plans"],
        "repaired",
        d["late"]["recovered"],
        "retained",
        d["late"]["wins_retained"],
    )
    print("Original data", d["prior"]["required"], "protected out of", d["prior"]["n"])
    print(
        "Agreement on fresh news versus previous checkpoint",
        d["agreement"]["panels"]["abc"]["joint"],
    )
    print(
        "Additional reviews versus previous checkpoint",
        d["extra"]["reviews"]["primary"],
    )
    return d


def trace(seed, position):
    data = summarize(ROOT / "evidence")
    case = next(
        (c for c in data["cases"] if c["seed"] == seed and c["position"] == position),
        None,
    )
    require(case is not None, "Choose an observed seed and position from the report")
    print(json.dumps(case, indent=2))


def check_agreement(p):
    table = read(p / "agree-lock.json")
    plans = read(p / "agree-plans.json")
    replay, _ = locked(p, "joint-closure", "agree-lock")
    require(
        replay["scores"] == read(p / "closure.json")["scores"],
        "Joint closure differed from selective replay",
    )
    require(
        table["plans"] == digest(p / "agree-plans.json")
        and table["control"] == digest(p / "selective-lock.json"),
        "Stale agreement plan",
    )
    total_edges = 0
    for s in map(str, SEEDS):
        plan = plans["records"][s]
        require(
            plan["score"]["missed"] == 0 and len(plan["banks"]) == 3,
            "Known regression in agreement model",
        )
        seen = set()
        for bank in plan["banks"]:
            for k, j, v in bank:
                require((k, j) not in seen and v > 0, "Reused connection")
                seen.add((k, j))
        total_edges += len(seen)
    results = {}
    for tag in ("abc", "reviews", "state_union", "webtext"):
        record = read(p / f"agree-{tag}.json")
        pre = read(p / f"agree-{tag}-pre.json")
        require(
            pre["models"] == digest(p / "agree-lock.json")
            and record["pre"] == digest(p / f"agree-{tag}-pre.json"),
            "Stale score",
        )
        require(set(record["scores"]) == SEEDSET, "Missing agreement seed")
        for s, r in record["scores"].items():
            v = pre["predictions"][s]
            require(
                r["digest"] == v["prediction"]
                and r["joint"]["changed"] == v["changed"]
                and r["joint"]["changed"] <= r["single"]["changed"],
                "Incorrect activation forecast",
            )
            if tag != "abc":
                control = read(p / f"focus-{tag}.json")["scores"][s]
                require(
                    control["primary"] == r["single"]
                    and control["simple"] == r["direct"],
                    "Changed comparator",
                )
        results[tag] = {
            method: sums(
                [r[method] for r in record["scores"].values()],
                ["n", "gained", "lost", "changed"],
            )
            for method in ("joint", "single", "direct", "reader")
        }
    return {"edges": total_edges, "panels": results}


def export(folder):
    """Materialize all revisions from the shipped parents and sparse edit records."""
    import torch
    from agreement import make_model
    from focus import Selective
    from preview import unpacked
    from study import freeze, restore, store

    folder = folder.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    source = ROOT / "sample"
    p = ROOT / "evidence/forecast"
    manifest = {}
    with torch.no_grad():
        for s in map(str, SEEDS):
            proposal = read(p / "before.json")["plans"][s]
            parent = {
                **proposal["parent"],
                "file": "revised.safetensors"
                if s == "157"
                else f"prior-{s}.safetensors",
            }
            model = restore(source, parent)
            recipe = read(p / "agree-plans.json")["records"][s]
            classes = recipe["classes"]
            joined = make_model(model, classes, recipe["banks"])
            focused = Selective(classes)
            focused.load_state_dict(
                {
                    k: v
                    for k, v in joined.state_dict().items()
                    if not k.startswith("extra.")
                }
            )
            model.veto.weight.add_(
                unpacked(model.veto.weight.shape, proposal["edits"][0]["patch"])
            )
            rows = {}
            for name, m, expected in [
                (
                    "direct",
                    model,
                    read(p / "confirmed.json")["records"][s]["checkpoint"],
                ),
                ("selective", focused, read(p / "selective-lock.json")["models"][s]),
                ("agreement", joined, read(p / "agree-lock.json")["models"][s]),
            ]:
                r = freeze(folder, m, f"{s}/{name}")
                require(
                    r["sha256"] == expected["sha256"],
                    "Rebuilt checkpoint differs from the recorded model",
                )
                rows[name] = {**expected, **r}
            manifest[s] = rows
    store(folder / "models.json", manifest)
    print("All 15 checkpoint hashes matched the recorded weights.")
