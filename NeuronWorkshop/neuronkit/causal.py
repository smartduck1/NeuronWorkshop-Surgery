"""Score recorded, paired interventions using exact recipient labels. No model imports."""

from collections import Counter
import math
from .thought import paired_effect


def trace_failures(boards):
    """Localize the earliest incorrect axis on a failed trajectory. This is a diagnostic association."""
    groups = {"wrong": Counter(), "regressions": Counter(), "recovered": Counter()}
    for r in boards:
        states = r["signals"]
        steps = [k for k in ("early", "late", "mid", "last") if k in states]
        if not steps:
            continue
        truth = "LR"[r["goal"] % 2] + "TB"[r["goal"] // 2]
        for j, word in enumerate(truth):
            failure = "readout"
            for k in steps:
                values = states.get(k + "_row", states[k]) if j else states[k]
                if values.count(max(values)) != 1:
                    failure = k + "_silent_or_tied"
                    break
                # In a second quarter turn the requested axis comes from the orthogonal axis.
                axis = 1 - j if k == "mid" else j
                target = r["middle"] if k == "mid" else r["goal"]
                match = values.index(max(values))
                if (target ^ match) & (1 << axis):
                    failure = k
                    break
            if r["out"]["full"][j] != word:
                groups["wrong"][failure] += 1
                if r["out"]["prior"][j] == word:
                    groups["regressions"][failure] += 1
            elif failure != "readout":
                groups["recovered"][failure] += 1
    return groups


def grouped_change(boards, key):
    """Compare the same paired decisions while resampling whole nouns or movement conditions."""
    reference, full, truth, groups = [], [], [], []
    for r in boards:
        reference.extend(r["out"]["prior"])
        full.extend(r["out"]["full"])
        truth.extend(("LR"[r["goal"] % 2], "TB"[r["goal"] // 2]))
        groups.extend([r[key]] * 2)
    d = paired_effect(reference, full, truth, groups)
    return {k: d[k] for k in ("points", "groups", "interval")}


def summarize(boards):
    """Paired binary questions. 'relevant' follows the donor's changed coordinate on the recipient axis."""
    if not boards:
        raise ValueError("empty panel")
    keys = set(boards[0]["out"])
    if not {"prior", "full"} <= keys:
        raise ValueError("need both runs")
    counts = {k: Counter() for k in sorted(keys)}
    states = {k: Counter() for k in sorted(boards[0]["signals"])}
    meta = Counter()
    by_form = {}
    seen = set()
    for r in boards:
        if (
            r["story"] in seen
            or set(r["out"]) != keys
            or set(r["signals"]) != set(states)
        ):
            raise ValueError("duplicate or mismatched panel")
        seen.add(r["story"])
        if type(r["goal"]) is not int or r["goal"] not in range(4):
            raise ValueError("invalid state")
        goal = r["goal"]
        truth = "LR"[goal % 2] + "TB"[goal // 2]
        opposite = "RL"[goal % 2] + "BT"[goal // 2]
        form = by_form.setdefault(str(r["form"]), Counter())
        form["n"] += 2
        for k, d in states.items():
            signal = r["signals"][k]
            if len(signal) != 4 or any(not math.isfinite(x) for x in signal):
                raise ValueError("invalid four-position scores")
            expected = (
                r["middle"]
                if k in ("mid", "mid_row", "prefix_mid", "prefix_mid_row")
                else goal
            )
            if max(signal) - min(signal) <= 1e-8:
                d["silent"] += 1
            elif signal.count(max(signal)) > 1:
                d["tied"] += 1
            elif signal.index(max(signal)) == expected:
                d["correct"] += 1
            else:
                d["wrong"] += 1
        for k, pair in r["out"].items():
            if len(pair) != 2 or any(c not in "LRTB?" for c in pair):
                raise ValueError("unknown output")
            d = counts[k]
            d["both"] += pair == truth
            for i, c in enumerate(pair):
                right = c == truth[i]
                orig = r["out"]["prior"][i] == truth[i]
                ok = r["out"]["full"][i] == truth[i]
                d["correct"] += right
                d["won"] += right and not orig
                d["lost"] += orig and not right
                d["other"] += c == "?"
                d["opposite"] += c == opposite[i]
                d["flipped_from_correct"] += ok and c == opposite[i]
                d["kept_correct"] += ok and right
                form[k] += right
        if {"relevant", "irrelevant"} <= keys:
            for i in range(2):
                meta["selective"] += (
                    r["out"]["full"][i] == r["out"]["irrelevant"][i] == truth[i]
                    and r["out"]["relevant"][i] == opposite[i]
                )
                if "erase" in keys and "rescue" in keys:
                    cut = (
                        r["out"]["full"][i] == truth[i]
                        and r["out"]["erase"][i] != truth[i]
                    )
                    meta["cut_lost"] += cut
                    meta["rescued"] += cut and r["out"]["rescue"][i] == truth[i]
    result = dict(
        failures=trace_failures(boards),
        questions=len(boards) * 2,
        boards=len(boards),
        runs=counts,
        signals=states,
        paired=meta,
        forms=by_form,
    )
    if all("noun" in r and "movement" in r for r in boards):
        result["clusters"] = {
            k: grouped_change(boards, k)
            for k in ("noun", "movement")
            if len({r[k] for r in boards}) >= 2
        }
    return result
