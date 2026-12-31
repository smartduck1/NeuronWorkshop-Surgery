"""Compare parameter combinations using uncertain evidence. No evaluation labels required."""

from math import comb, isfinite

from verdict import check


def tally(before, after, belief):
    win = loss = 0.0
    count = 0
    for a, b, p in zip(before, after, belief, strict=True):
        if a != b:
            win += p[b]
            loss += p[a]
            count += 1
    return {
        "gain": win,
        "loss": loss,
        "net": win - loss,
        "other": count - win - loss,
        "changes": count,
    }


def portfolio(votes, belief, base="mask00", full="mask31"):
    check(len(belief) > 0, "Empty evidence")
    width = len(belief[0])
    check(
        width > 1
        and all(
            len(row) == width
            and all(isfinite(x) and 0 <= x <= 1 for x in row)
            and abs(sum(row) - 1) < 1e-7
            for row in belief
        ),
        "Bad probabilities",
    )
    check(
        all(
            len(v) == len(belief) and all(type(y) is int and 0 <= y < width for y in v)
            for v in votes.values()
        ),
        "Class IDs and evidence do not match",
    )
    return {
        k: {
            **tally(votes[base], v, belief),
            "against_full": tally(votes[full], v, belief),
        }
        for k, v in votes.items()
    }


def choose(scores, full="mask31"):
    # Penalizing each loss twice as much as a gain also counts losses inside the net change.
    return {
        "gain": max(scores, key=lambda k: scores[k]["net"]),
        "cautious": max(scores, key=lambda k: scores[k]["net"] - scores[k]["loss"]),
        "preserve": max(
            (k for k in scores if scores[k]["loss"] <= scores[full]["loss"]),
            key=lambda k: scores[k]["net"],
        ),
    }


def decompose(values, n=5):
    """Exact Shapley values for every subset of n jointly edited groups, relative to mask00."""
    out = []
    for j in range(n):
        bit = 1 << j
        row = {}
        for key in ("net", "gain", "loss"):
            x = 0.0
            for m in range(1 << n):
                if m & bit:
                    continue
                x += (values[f"mask{m | bit:02}"][key] - values[f"mask{m:02}"][key]) / (
                    n * comb(n - 1, m.bit_count())
                )
            row[key] = x
        out.append(row)
    return out


def plan(votes, belief):
    result = portfolio(votes, belief)
    return {"scores": result, "choices": choose(result), "effects": decompose(result)}
