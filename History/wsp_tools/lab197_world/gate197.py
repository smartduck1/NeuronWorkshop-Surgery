"""Mandatory combined check for the 197 repair. A partial replay can never authorize promotion."""

from base197 import *


def evaluate(src=WORLD / "shield"):
    root = Path(src)
    lock = read(root / "lock.json")
    summary = read(root / "metrics.json")
    audit = read(root / "audit.json")
    trace = read(root / "trace.json")
    need(
        sha(root / "lock.json") == summary["lock"]
        and sha(root / "edit.safetensors") == lock["edit"] == trace["delta"],
        "unverified weights",
    )
    need(
        lock["parent"] == trace["model"] == read(FINAL / "experiment.json")["model"],
        "wrong parent",
    )
    need(sha(root / "audit.json") == trace["audit"], "incorrect post-lock test")
    need(
        set(audit["summary"]) == {"replay", "replay_poses", "wording", "new_poses"},
        "partial test",
    )
    rows = read(root / "new.json")
    old = read(SITE / "guarded/effects.json")["rows"]
    prior = {(z["task"], z["question"]): z for z in old if z["group"] == "new"}
    need(
        len(rows) == len(prior) and sum(z["n"] for z in rows) == 3464,
        "missing original trials",
    )
    held = 0
    restored = 0
    for row in rows:
        ref = prior.pop((row["task"], row["question"]))
        need(
            row["truth"] == ref["truth"] and row["baseline"] == ref["baseline"],
            "original comparison changed",
        )
        if row["task"] == 1:
            held += sum(row["edited"][i] == row["truth"][i] for i in ref["wins"])
        restored += sum(row["edited"][i] == row["truth"][i] for i in ref["losses"])
    outcomes = {}
    for key, n in [
        ("replay", 3472),
        ("replay_poses", 637),
        ("wording", 2144),
        ("new_poses", 784),
    ]:
        cases = [z for z in audit["rows"] if z["panel"] == key]
        need(len(set(z["prompt"] for z in cases)) == len(cases), "duplicate question")
        answers = [
            t
            for row in cases
            for t in zip(row["original"], row["edited"], row["truth"], strict=True)
        ]
        counts = dict(
            n=len(answers),
            before=sum(a == g for a, b, g in answers),
            after=sum(b == g for a, b, g in answers),
            lost=sum(a == g != b for a, b, g in answers),
            gained=sum(a != g == b for a, b, g in answers),
        )
        need(
            counts == audit["summary"][key] and len(answers) == n,
            "incorrect trial counts",
        )
        outcomes[key] = counts
    failures = sum(z["lost"] for z in outcomes.values())
    clean = bool(
        held == 251
        and restored == 52
        and failures == 0
        and summary["eligible"]
        and audit["eligible"]
        and all(z["losses"] == 0 for z in summary["results"].values())
    )
    return dict(
        eligible=clean,
        kept=held,
        recovered=restored,
        losses=failures,
        tests=outcomes,
        edit=lock["edit"],
        model=lock["parent"],
        source=trace["audit"],
    )


if __name__ == "__main__":
    result = evaluate()
    print(json.dumps(result, indent=2))
    args = [arg for arg in sys.argv[1:] if arg != "--require-clean"]
    if args:
        write(Path(args[0]), result)
    if "--require-clean" in sys.argv and not result["eligible"]:
        sys.exit(3)
