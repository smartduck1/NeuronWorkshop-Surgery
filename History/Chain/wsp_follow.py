"""When a reserve exposes a loss, open a new branch. Keep the original result and test the entire subset lattice."""

from pathlib import Path
import sys, itertools
from wsp_q4_trace import Bench, LABELS, check, ORIGIN, recipe, bits, read, save, sha
from wsp_intervene import describe, same
from wsp_validate_weights import fresh, complete
from wsp_math_review import reviewed


def pairs(job):
    evidence = complete(job / "replay")
    cohort = read(job / "preregistered.json")["deck"]
    old = {v["id"]: v for v in evidence if v["mask"] == ORIGIN}
    new = {v["id"]: v for v in evidence if v["mask"] == "1" * 36}
    check(
        len(evidence) == 2 * len(cohort) and set(old) == set(new) == set(cohort),
        "cohort drift",
    )
    return cohort, old, new


def lattice(mask):
    ids = [j for j, v in enumerate(mask) if v == "1"]
    check(1 <= len(ids) <= 8, "require one to eight toggles")
    return [
        "".join("1" if j in grp else "0" for j in range(36))
        for k in range(len(ids) + 1)
        for grp in itertools.combinations(ids, k)
    ]


def minimal_sets(bank):
    found = []
    for m in sorted(bank, key=lambda x: x.count("1")):
        on = {j for j, t in enumerate(m) if t == "1"}
        if not any(prev <= on for prev in found):
            found.append(on)
    return [[LABELS[j] for j in sorted(q)] for q in found]


def follow(folder, path):
    deck, old, new = pairs(folder)
    prior = read(folder / "recipe.json")
    full = bits(prior["name"])
    ok0 = {k: reviewed(deck[k], v) for k, v in old.items()}
    ok1 = {k: reviewed(deck[k], v) for k, v in new.items()}
    gained = [k for k in deck if ok1[k] and not ok0[k]]
    lost = [k for k in deck if ok0[k] and not ok1[k]]
    kept = [k for k in deck if ok0[k] and ok1[k]]
    check(gained and lost, "no conflicting paths")
    # A disjoint final probe is drawn and recorded before any new mask is run.
    other = fresh(174159321)
    check(
        not {x["prompt"] for x in deck.values()}
        & {x["prompt"] for x in other.values()},
        "reused fresh cases",
    )
    masks = lattice(full)
    path.mkdir(exist_ok=False)
    save(
        path / "plan.json",
        dict(
            source=sha(folder / "summary.json"),
            weights=prior["sha256"],
            mask=full,
            losses=lost,
            gains=gained,
            kept=kept,
            new=other,
            review=sha(Path(__file__).with_name("wsp_math_review.py")),
        ),
    )
    print(
        "investigate",
        lost,
        "protect",
        gained,
        len(kept),
        "masks",
        len(masks),
        flush=True,
    )
    outcome = {}
    witnesses = []
    rescues = {}
    with Bench(path / "engine") as b:
        for key in lost:
            controls = []
            for m, prev in ((ORIGIN, old), (full, new)):
                r, _ = b.run(deck[key], m, "reproduce")
                same(r, prev[key])
                controls.append(r)
            if controls[0]["ok"] != controls[1]["ok"]:
                describe(b, deck, key, controls, trial=full)
        for m in masks:
            status = {}

            def test(k):
                row, _ = b.run(deck[k], m, "subset")
                status[k] = dict(
                    ok=reviewed(deck[k], row), answer=row["answer"], ids=row["ids"]
                )
                if m in (ORIGIN, full):
                    same(row, (old if m == ORIGIN else new)[k])
                return status[k]["ok"]

            restored = all([test(k) for k in lost])
            # A failed guard proves this mask cannot keep the whole set. All early exits are explicit.
            if restored:
                for k in gained:
                    if not test(k):
                        break
            works = (
                restored
                and len(status) == len(lost + gained)
                and all(z["ok"] for z in status.values())
            )
            if works:
                witnesses.append(m)
            outcome[m] = dict(
                recipe=recipe(m),
                restored=restored,
                all_changes_preserved=works,
                results=status,
            )
            if len(outcome) % 8 == 0:
                print("tested", len(outcome), "feasible", len(witnesses), flush=True)
        for k in lost:
            bad = [m for m in masks if not outcome[m]["results"][k]["ok"]]
            recoveries = [
                "".join(str(int(t != q)) for t, q in zip(m, full))
                for m in masks
                if m not in bad
            ]
            rescues[k] = dict(
                minimal_bad=minimal_sets(bad),
                minimal_removals=minimal_sets(recoveries),
                failed_subsets=len(bad),
            )
        save(
            path / "subsets.json",
            dict(outcomes=outcome, causes=rescues, feasible=witnesses),
        )
        veto = {}
        chosen = None
        for m in witnesses:
            for k in kept:
                r, _ = b.run(deck[k], m, "capability_guard")
                if not reviewed(deck[k], r):
                    veto[m] = k
                    break
            if m not in veto:
                chosen = m
                break
        print("survivor", recipe(chosen) if chosen else "none", flush=True)
        save(path / "selected.json", dict(chosen=chosen, veto=veto))
        if chosen:
            results = {}
            for k in reversed(lost + gained):
                r, _ = b.run(deck[k], chosen, "confirm_guard")
                check(
                    reviewed(deck[k], r)
                    and r["ids"] == outcome[chosen]["results"][k]["ids"],
                    "unstable rescue",
                )
            for k, item in other.items():
                results[k] = []
                for m in (ORIGIN, chosen):
                    row, _ = b.run(item, m, "fresh_transfer")
                    results[k].append(
                        dict(answer=row["answer"], ok=reviewed(item, row))
                    )
            save(path / "new.json", results)
    complete(path / "engine")
    save(
        path / "complete.json",
        dict(
            subsets=sha(path / "subsets.json"),
            chosen=chosen,
            receipt=sha(path / "engine/complete.json"),
        ),
    )


if __name__ == "__main__":
    follow(Path(sys.argv[1]), Path(sys.argv[2]))
