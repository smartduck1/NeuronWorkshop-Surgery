"""Revisit only budget cutoffs, using exact stored profiles and checking the original token prefix."""

import gzip, json
from pathlib import Path
from live_results import audit, mark, MODES
from wsp_q4_trace import sha, save, check
from repair import loadrun


def longer(model, evidence, weights, out, budget=128):
    original = json.loads(gzip.decompress(Path(evidence).read_bytes()))
    prior = audit(original)
    check(
        model == prior["model"] and sha(weights) == original["source"]["proposal"],
        "different proposal",
    )
    check(48 < budget <= (256 if model == "inkling" else 128), "diagnostic budget")
    pending = {}
    for part, block in prior["reports"].items():
        for k in block["summary"]["pending"]:
            panel = original["panels"][part]
            raw = [z for m in MODES for z in panel["groups"][m][0] if z["id"] == k]
            if not any(z["stop"] == "length" for z in raw):
                continue
            check(
                all(budget > z["limit"] for z in raw),
                "choose a budget above the original limit",
            )
            pending[k] = (
                panel["cases"][k],
                {
                    m: next(z for z in panel["groups"][m][0] if z["id"] == k)
                    for m in MODES
                },
            )
    check(pending, "no incomplete questions")
    out.mkdir(parents=True, exist_ok=False)
    save(
        out / "plan.json",
        dict(
            model=model,
            budget=budget,
            cases=list(pending),
            source=sha(evidence),
            weights=sha(weights),
        ),
    )
    if model == "qwen":
        from q_native import QSession as Engine, packed
    else:
        from ink_native import InkSession as Engine, base, edit
    results = []
    seen = {}
    with Engine(out / "run") as b:
        if model == "qwen":
            profiles = (
                packed(b.weights.old),
                packed(b.weights.new),
                b.weights.load(weights),
            )
        else:
            profiles = (base, edit, weights)
        for run in range(2):
            for key in list(pending)[:: 1 if not run else -1]:
                item, parents = pending[key]
                for name, spec in list(zip(MODES, profiles))[:: 1 if not run else -1]:
                    baseline = parents[name]
                    r = b.run(item, spec, f"extended.{name}.{run}", limit=budget)[0]
                    use = (
                        "controller"
                        if name == "proposal"
                        and original["source"].get("variant") == "controller"
                        and "controller" in original["source"]["masks"]
                        else name
                    )
                    check(
                        r.get("profile", r["mask"]) == original["source"]["masks"][use]
                        and r["prompt_ids"] == baseline["prompt_ids"]
                        and r["force"][0] < 0
                        and r["layer"] is None,
                        "mismatched diagnostic input",
                    )
                    verdict = mark(item, r["answer"], r["stop"])
                    prefix = r["ids"][: len(baseline["ids"])] == baseline["ids"]
                    if baseline["stop"] == "stop":
                        prefix = (
                            prefix
                            and r["ids"] == baseline["ids"]
                            and r["stop"] == "stop"
                        )
                    if run == 0:
                        seen[(key, name)] = (r["ids"], r["stop"])
                    stable = seen[(key, name)] == (r["ids"], r["stop"])
                    results.append(
                        dict(
                            id=key,
                            run=run,
                            profile=name,
                            same_prefix=prefix,
                            same_repeat=stable,
                            stop=r["stop"],
                            n=len(r["ids"]),
                            answer=r["answer"],
                            **verdict,
                        )
                    )
                    print(
                        run,
                        key,
                        name,
                        len(r["ids"]),
                        r["stop"],
                        prefix,
                        stable,
                        verdict["ok"],
                        flush=True,
                    )
    check(
        len(loadrun(out / "run")) == len(results) == len(pending) * 6,
        "long diagnostic coverage",
    )
    save(
        out / "report.json",
        dict(
            source=sha(evidence),
            profiles=original["source"]["masks"],
            budget=budget,
            results=results,
            receipt=sha(out / "run/complete.json"),
        ),
    )
