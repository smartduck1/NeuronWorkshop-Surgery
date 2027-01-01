"""Challenge the decision rule with sham edits, known positives, reversals and clustered duplicates."""

import argparse
import math
from pathlib import Path

from wsp_equivalence import regrade
from wsp_verdict import analyse, deck_data, gate, load_family, require, sign, write


def operating_curve(groups, alpha):
    """Conditional probability of clearing the sign screen, given independent non-tied groups."""
    out = []
    for n in range(1, groups + 1):
        minimum = next((k for k in range(n // 2 + 1, n + 1) if sign(k, n - k) <= alpha), None)

        def rate(p):
            if minimum is None:
                return 0.0
            return sum(math.comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(minimum, n + 1))

        out.append(
            dict(non_ties=n, min_wins=minimum, fair_sign=rate(0.5), win_probability_80=rate(0.8))
        )
    return out


def simulate(plan, rows):
    families = list(plan["families"])
    ordered = sorted({c["group"] for c in rows if c["split"] == "fresh"})

    def make(mode):
        def observation(c, t):
            p = c["group"]
            change = p in ordered[:9]
            base = int(c["split"] == "anchor" or p in ordered[12:22])
            if mode == "duplicate":
                change = p == ordered[0]
            ok = base
            if t[0] == "3":
                if mode in ("improve", "guard", "reversal", "duplicate") and change:
                    ok = 1
                if mode == "guard" and c["id"] == "python12":
                    ok = 0
                if mode == "reversal" and t[1] == "b" and change:
                    ok = 0
            val = str(c["expected"]) if ok else "?"
            if mode == "rewrite" and t[0] == "3":
                val = "**" + val + "**"
            return dict(ok=ok, status="correct" if ok else "wrong", answer=val)

        sample = rows.copy()
        if mode == "duplicate":
            case = next(c for c in rows if c["group"] == ordered[0])
            sample.extend(dict(case, id="copy" + str(j)) for j in range(200))
        return analyse(
            sample, {t: {c["id"]: observation(c, t) for c in sample} for t in plan["run_order"]}
        )

    results = {}
    for mode in ("unchanged", "rewrite", "improve", "guard", "reversal", "duplicate"):
        pair = gate({families[0]: make(mode), families[1]: make("unchanged")}, plan)
        v = pair[families[0]]
        require((not v["blockers"]) == (mode == "improve"), "unexpected screen outcome " + mode)
        results[mode] = dict(
            decision=v["decision"],
            blockers=v["blockers"],
            holm=v["holm"],
            groups=v["by_split"]["fresh"]["groups"],
            rows=v["by_split"]["fresh"]["n"],
        )
    return results


def sham(rows, runs):
    """Enumerate all ordered pairs at identical weights. Reused passes are dependent diagnostics."""
    out = {}
    for k in "03":
        tests = []
        for i, j in (("a", "c"), ("a", "b"), ("b", "c")):
            fresh = [c for c in rows if c["split"] == "fresh"]
            diffs = [runs[k + j][c["id"]]["ok"] - runs[k + i][c["id"]]["ok"] for c in fresh]
            tests.append(
                dict(pair=i + j, gain=sum(diffs), fixed=diffs.count(1), lost=diffs.count(-1))
            )
        out[k] = tests
    return out


def calibration(deck, trials):
    data = deck_data(deck)
    plan, _, rows = data
    curve = operating_curve(
        len({c["group"] for c in rows if c["split"] == "fresh"}),
        plan["alpha"] / len(plan["families"]),
    )
    empirical = {}
    for f in plan["families"]:
        reruns, _ = regrade(rows, load_family(f, trials, data))
        baseline = analyse(rows, reruns)
        sham_pairs = sham(rows, reruns)
        apparent = baseline["by_split"]["fresh"]["paired"]
        noise = max(abs(v["gain"]) for arm in sham_pairs.values() for v in arm)
        empirical[f] = dict(
            sham=sham_pairs,
            max_sham_magnitude=noise,
            matched_gains=[v["fixes"] - v["losses"] for v in apparent],
            larger_than_every_sham=all(v["fixes"] - v["losses"] > noise for v in apparent),
        )
    return dict(
        synthetic=simulate(plan, rows),
        screen=curve,
        empirical=empirical,
        note="Sham pairs reuse runs. They measure observed instability, not independent false-positive probabilities. Screen rates assume independent non-tied template signs, the first Holm cutoff, and ignore additional vetoes.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--deck", type=Path, default=Path("deck"))
    p.add_argument("--trials", type=Path, default=Path("trials"))
    a = p.parse_args()
    v = calibration(a.deck, a.trials)
    write(a.out, v)
    for k, r in v["empirical"].items():
        print(k, r["matched_gains"], r["max_sham_magnitude"])
