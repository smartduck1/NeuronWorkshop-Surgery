"""Load each Inkling file directly in an independent engine. Compare switch, static, and draft paths."""

import sys
from pathlib import Path
from ink_native import InkWeights, InkSession
from wsp_q4_trace import read, save, sha, check
from live_rubric import reviewed
from repair import loadrun
from wsp_chaintrace import split


def run(parents, study, out, matrix=None, *, only_matrix=False):
    check(not only_matrix or matrix is not None, "need controller file")
    p = loadrun(parents / "run")
    s = loadrun(study / "run")
    plan = read(study / "plan.json")
    deck = {**plan["deck"], **plan["reserve"]}
    raw = []
    for idx, name in enumerate(("base", "donor", "proposal")):
        select = [
            r for r in s if r["tag"] in ("reserve." + name + ".0", "dev." + name + ".0")
        ]
        if idx < 2:
            select.extend(r for r in p if r["tag"] == "parent" and r["spec"][0] == idx)
        raw.append({r["id"]: r for r in select})
    files = [*InkWeights().files, study / "proposal.safetensors"]
    if matrix:
        check(
            sha(matrix / "proposal.safetensors") == read(matrix / "frozen.json")["sha"],
            "unexpected controller file",
        )
        rows = {
            v["id"]: v for v in loadrun(matrix / "run") if v["tag"] == "dev.proposal.0"
        }
        check(set(rows) == set(deck), "mismatched controller panel")
        raw.append(rows)
        files.append(matrix / "proposal.safetensors")
    panel = [k for k, x in deck.items() if len({reviewed(x, r[k]) for r in raw}) > 1]
    # Also include stable and truncated controls sampled before seeing static outputs.
    for ids in (list(plan["deck"]), list(plan["reserve"])):
        panel.extend(k for k in ids[::23] if k not in panel)
    panel.extend(
        k for k in deck if k not in panel and any(r[k]["stop"] != "stop" for r in raw)
    )
    out.mkdir(parents=True, exist_ok=False)
    save(
        out / "selection.json", dict(ids=panel, source=sha(study / "run/complete.json"))
    )
    result = []
    for idx, path in enumerate(files):
        if only_matrix and idx != 3:
            continue
        file = path.resolve()
        for draft in (False, True):
            tag = ["base", "donor", "proposal", "matrix"][idx] + (
                "-draft" if draft else "-plain"
            )
            trial = dict(
                tag=tag,
                count=len(panel),
                source=sha(file),
                changed=[],
                gains=[],
                losses=[],
                repeat=[],
                drafted=0,
                correct=0,
            )
            first = {}
            with InkSession(out / tag, reference=file, draft=draft) as session:
                for i, keys in enumerate((panel, list(reversed(panel)))):
                    for k in keys:
                        row = session.original(deck[k], i)
                        ref = raw[idx][k]
                        check(row["prompt_ids"] == ref["prompt_ids"], "prompt changed")
                        if i:
                            if (
                                row["ids"] != first[k]["ids"]
                                or row["stop"] != first[k]["stop"]
                            ):
                                trial["repeat"].append(k)
                            continue
                        first[k] = row
                        trial["drafted"] += int(row["done"].split()[7])
                        a, b = reviewed(deck[k], ref), reviewed(deck[k], row)
                        trial["correct"] += int(b)
                        if a != b:
                            trial["gains" if b else "losses"].append(k)
                        if row["ids"] != ref["ids"] or row["stop"] != ref["stop"]:
                            trial["changed"].append(
                                dict(
                                    id=k,
                                    first=split(ref["ids"], row["ids"]),
                                    left=ref["answer"],
                                    right=row["answer"],
                                )
                            )
            trial["receipt"] = sha(out / tag / "complete.json")
            result.append(trial)
            save(out / (tag + ".json"), trial)
            print(
                tag,
                len(panel),
                len(trial["changed"]),
                trial["losses"],
                trial["gains"],
                len(trial["repeat"]),
                flush=True,
            )
    save(out / "summary.json", result)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
