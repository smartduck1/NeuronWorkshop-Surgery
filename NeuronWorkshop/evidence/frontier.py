"""Recount the paired evidence with the Python standard library.

Run python evidence/frontier.py in the extracted kit. This is a consistency
check on aggregate observations, not a new run of the private model. It
cannot authenticate its input. Verify the archive digest before opening it.
"""

from __future__ import annotations
import json
import math
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent


def need(ok, why):
    if not ok:
        raise ValueError(why)


def read(path):
    def unique(pairs):
        result = dict(pairs)
        need(len(pairs) == len(result), "repeated JSON key")
        return result

    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def numbers(x):
    if type(x) is list:
        for i in x:
            numbers(i)
    elif type(x) is dict:
        for v in x.values():
            numbers(v)
    elif type(x) is float:
        need(math.isfinite(x), "nonfinite measurement")
    else:
        need(x is None or type(x) in (bool, int, str), "invalid measurement")


def counts(seq, n):
    need(
        type(seq) is list and len(seq) == n and all(type(i) is int and i >= 0 for i in seq),
        "malformed counts",
    )


def tally(cells, layout):
    """Stored bits are old natural, new natural, old shuffled, new shuffled."""
    counts(cells, 16)
    a, b = [(8, 4), (2, 1)][layout]
    bins = [0] * 4
    for mask, w in enumerate(cells):
        bins[2 * bool(a & mask) + bool(b & mask)] += w
    return bins[2] + bins[3], bins[1] + bins[3], bins[1], bins[2]


def media(data, lines):
    panels = data["panels"]
    need(set(panels) == {"A", "A2", "B", "B2", "pairs", "external", "screen"}, "missing media set")
    tasks = ["listen", "same", "opposite", "find"]
    for key, value in panels.items():
        n = value["boards"]
        need(type(n) is int and n > 0, "invalid board count")
        p = value["panel"]
        for k in tasks + ["all", "complete"]:
            x = p[k]["transitions"]
            counts(x, 16)
            need(
                sum(x) == n * (8 if k == "all" else 1 if k == "complete" else 2),
                "missing responses",
            )
            for j in range(2):
                a, b, w, l = tally(x, j)
                if k != "complete":
                    c = p[k]["changed"][j]
                    need(w + l <= c <= sum(x) - (a - l), "inconsistent changed-label count")
                    if k == "all":
                        u, v, _, _ = tally(p["complete"]["transitions"], j)
                        need(
                            8 * u <= a <= 7 * n + u and 8 * v <= b <= 7 * n + v,
                            "complete board bound",
                        )
        cells = p["all"]["transitions"]
        for field in ("transitions", "changed"):
            expected = [sum(t) for t in zip(*(p[k][field] for k in tasks), strict=True)]
            need(expected == p["all"][field], "task totals disagree")
        before, after, won, lost = tally(cells, 0)
        h = value["board_deltas"]
        counts(h, 17)
        need(
            sum(h) == n and sum((i - 8) * v for i, v in enumerate(h)) == after - before,
            "board totals disagree",
        )
        alt = value["normalized_words"]
        need(
            before <= alt["before"] <= n * 8
            and after <= alt["after"] <= n * 8
            and alt["stable_losses"] <= alt["first_lost"]
            and alt["other_side"] <= alt["first_lost"],
            "alias check",
        )
        low, high = value["interval"]
        need(-100 <= low <= high <= 100, "invalid interval")
        if key == "external":
            need(
                (n, before, after, won, lost, cells[5], cells[10])
                == (1000, 5662, 7171, 1733, 224, 1730, 223),
                "external counts",
            )
            lines.append(
                f"External pairs, {before} to {after} of {n * 8}. Gained {won}, lost {lost}. Across both orders, {cells[5]} gains and {cells[10]} losses."
            )
        for name in ("listen", "same", "opposite", "find", "all", "complete"):
            small = panels["screen"]["panel"][name]["transitions"]
            large = panels["external"]["panel"][name]["transitions"]
            need(all(a <= b for a, b in zip(small, large, strict=True)), "screen is not a subset")

    for label, row in data["switches"].items():
        n = panels[row["panels"][0]]["boards"]
        need(all(panels[k]["boards"] == n for k in row["panels"]), "misaligned boards")
        full = 2 ** (2 * len(row["panels"])) - 1
        for kind, table in row["cells"].items():
            seen = set()
            for x in table:
                counts(x, 3)
                a, b, w = x
                need(a <= full and b <= full and w > 0 and (a, b) not in seen, "bad mask or weight")
                seen.add((a, b))

            def total(test):
                return sum(w for a, b, w in table if test(a, b))

            need(total(lambda a, b: True) == n, "switch coverage")
            actual = dict(
                earlier_any=total(lambda a, b: a),
                new_all=total(lambda a, b: b == full),
                retained=total(lambda a, b: a and b == full),
                threatened=total(lambda a, b: a and b != full),
                reliable_gain=total(lambda a, b: not a and b == full),
                stable_loss=total(lambda a, b: a == full and not b),
            )
            need(actual == row["scores"][kind], "switch mask accounting")
            need(
                total(lambda a, b: a == full) == row["always"][0][kind]
                and actual["new_all"] == row["always"][1][kind],
                "unmatched stable count",
            )
        for j in range(2):
            r = row["always"][j]
            stable, wrong = row["stable_correct_or_wrong"][j], row["stable_wrong"][j]
            need(
                0 <= r["complete"] <= r["grounded"] <= stable <= r["switched"] <= n
                and stable == r["grounded"] + wrong,
                "identity grounding",
            )
        if label == "external":
            old, new = row["always"]
            need([old["complete"], new["complete"]] == [128, 624], "stable completions")
            lines.append(
                f"All eight correct in both orders, {old['complete']} to {new['complete']} of {n}. Stable switches {new['switched']}, correctly named {new['grounded']}."
            )


def gains(t):
    n = t.get("total", t.get("n"))
    a = t.get("before", t.get("was"))
    b = t.get("after", t.get("now"))
    w, l = t["gained"], t["lost"]
    counts([n, a, b, w, l], 5)
    need(0 <= l <= a <= n and w <= n - a and a + w - l == b, "paired gain or loss mismatch")


def grade(t):
    need(
        0 <= t["exact"] <= t["same"] <= t["total"]
        and t["same"] + t["unresolved"] + t["incorrect"] == t["total"]
        and min(t["unresolved"], t["incorrect"]) >= 0
        and 0 <= t["compliant"] <= t["total"],
        "number tally",
    )


def contracts(entries, n):
    cells = [[0] * 3 for _ in range(3)]
    total = 0
    for kind, record in entries.items():
        if kind == "all":
            continue
        grid = record["transitions"]
        need(len(grid) == 3, "contract shape")
        for i, line in enumerate(grid):
            counts(line, 3)
            for j, c in enumerate(line):
                cells[i][j] += c
        need(
            0 <= record["changed_both_correct"] <= min(record["changed"], grid[2][2]),
            "alternate grade",
        )
        total += record["changed"]
    a = entries["all"]
    need(
        a["transitions"] == cells and sum(map(sum, cells)) == n and total == a["changed"],
        "contract totals",
    )
    return cells[1][2], cells[2][1]


def questions(r, lines):
    familiar = r["familiar"]
    need(set(map(int, familiar)) == {121, -56, 83, -113, -72}, "wrong layout set")
    for t in familiar.values():
        need(
            t["minimum"] > 0
            and t["n"] == t["correct"] == 5928
            and t["previous"] == 5112
            and t["gains"] == 816
            and t["lost"] == 0,
            "retention failure",
        )
    lines.append(
        f"Familiar decisions, 5112 retained and 816 additional in {len(familiar)} layouts."
    )
    total = before = after = identical = 0
    wins = losses = graded = controls = fired = 0
    for section in ("integers", "instructions"):
        for k, d in r[section].items():
            pa, pb = d["original"], d["measured"]
            z = d["change"]
            gains(z)
            grade(pa)
            grade(pb)
            n = pa["total"]
            need(
                n == pb["total"] == z["total"]
                and z["after"] == pb["same"]
                and z["before"] == pa["same"],
                "paired values",
            )
            if "new_expressions" in d:
                for u in d["new_expressions"].values():
                    grade(u)
                    need(u["total"] <= n, "subset too large")
            t = d["activity"]
            need(t["controls"] + n == d["requests"] and 0 <= t["active"] <= n, "question count")
            if section == "integers":
                grade(d["repeat"])
                need(
                    d["repeat"] == pb
                    and d["identical_tokens"] == n
                    and z["lost"] == 0
                    and t["controls"] == 0,
                    "integer replay",
                )
                total += n
                before += pa["same"]
                after += pb["same"]
                identical += d["identical_tokens"]
                continue
            x, y = d["trigger_pairs"], d["control_change"]
            counts(x, 4)
            counts(y, 4)
            need(
                n == t["controls"] == sum(x) == sum(y)
                and x[1] + x[3] == t["opened"] == y[2] + y[3]
                and x[2] + x[3] == t["active"]
                and t["altered_controls"] == y[1] + y[3],
                "activation effects",
            )
            s = d["contracts"]
            need(
                n == s["all"]
                and s["changed"] == t["altered_controls"]
                and s["changed_eligible"] <= s["changed"]
                and s["fired"] <= t["opened"]
                and s["eligible"] <= n,
                "request counts",
            )
            w, l = contracts(s["details"], s["eligible"])
            wins += w
            losses += l
            graded += s["eligible"]
            controls += n
            fired += t["opened"]
    need((before, after, total, identical) == (1110, 1920, 1920, 1920), "integer totals")
    need((wins, losses, graded, controls, fired) == (5, 20, 208, 384, 108), "instructions")
    lines.append(
        f"Arithmetic, {before} to {after} of {total}. Identical token lists on {identical} repeats."
    )
    lines.append(
        f"Instruction controls, {fired} activations out of {controls}. Among {graded} selected requests, {wins} definite gains and {losses} definite losses."
    )


def hardware(r, lines):
    for key, q in r["storage"].items():
        need(
            q["selected"] > 0 and q["channels"] == q["connected"] and q["blocked"] == 0,
            "disconnected channel",
        )
        for weights in q.get("storage", {}).values():
            need(
                weights["least"] == weights["most"] > 0
                and weights["elements"] == weights["nonzero"] == q["channels"] * weights["least"],
                "bad density",
            )
    for k, v in r["added"].items():
        need(v["connected"] == v["channels"] and v["disconnections"] == 0, "disconnected addition")
        need(
            (v["channels"], v["unchanged_prefix"]) == ((32, 0) if k == "inherited" else (44, 32)),
            "prefix lost",
        )
    coords = r["coordinates"]
    need(
        coords["joint"] == coords["first"] + coords["second"] and coords["new_scales"] > 0,
        "coordinate count",
    )
    x = read(HERE / "conflict.json")
    q = r["conflict"]
    n = len(x["gains"])
    need(
        x["cases_total"] == q["required"] == 5928
        and q["calls"] == x["solver_calls"]
        and n == x["runs"] == 12,
        "conflict study size",
    )
    legal = []
    for t in x["cases"]:
        need(len(t["correct"]) == len(t["ratios"]) == n, "conflict shape")
        legal.append(
            {
                i
                for i, (ok, ratios) in enumerate(zip(t["correct"], t["ratios"], strict=True))
                if ok and min(ratios) >= x["minimum"]
            }
        )
    need(
        len(legal) == q["size"] == 2
        and all(legal)
        and not set.intersection(*legal)
        and q["minimum_failures"] == 1,
        "requirements are compatible",
    )
    for mark in x["edited"]:
        t = r["turn"]["pre-turn-" + str(mark["batch"])]
        need(
            mark["both_correct"]
            and all(min(v) >= x["minimum"] for v in mark["ratios"])
            and t["right"] == mark["right"] == q["required"]
            and t["competing"]["loss"] == mark["breaches"] == 0
            and t["competing"]["worst"] >= x["minimum"]
            and t["helped"] == mark["weak"],
            "incomplete rotation check",
        )
    need(x["changed_values"] == coords["second"] and len(x["edited"]) == 3, "edit counts")
    lines.append(
        f"All 32 inherited channels remain connected beside 12 new ones. Two requirements conflict at every one of {n} sampled gains."
    )


def time_and_space(r, lines):
    a = r["temporal"]
    fresh = ["beyond", "dismiss", "contrary"]
    for name, items in a.items():
        for k, t in items.items():
            n = t["n"]
            need(
                2 * t["both"] <= t["right"] <= n // 2 + t["both"] and 0 <= t["position"] <= n,
                "invalid paired temporal count",
            )
            for field, prior in [("exchange", "disconnected"), ("agreement", "earlier")]:
                if field not in t:
                    continue
                q = t[field]
                need(
                    q["same"] + q["won"] + q["lost"] == n
                    and q["prior"] == q["kept"] + q["lost"]
                    and t["right"] == q["kept"] + q["won"],
                    "inconsistent temporal gain or loss",
                )
                if k in fresh:
                    need(q["prior"] == a[prior][k]["right"], "wrong clock reference")
    z = [a["current"][k] for k in fresh]
    n = sum(t["n"] for t in z)
    good = sum(t["right"] for t in z)
    old, w, l = [sum(t["agreement"][field] for t in z) for field in ["prior", "won", "lost"]]
    need((n, good, old, w, l) == (432, 389, 370, 31, 12), "clock totals")
    need(a["copy"]["beyond"] == a["current"]["beyond"], "replay changed")
    p = r["pulse"]["experiment"]
    need(len(p) == 2, "missing intervention direction")
    for v in p.values():
        for k, x in v.items():
            swapped = k == "other"
            need(
                x["matches_other_decision"] == x["matches_other_map"] == swapped
                and x["unrelated_unchanged"] == x["rows"] - int(swapped),
                "timing intervention controls",
            )
    need(
        p["32"]["sham"]["quantity"] == p["kv25"]["other"]["quantity"]
        and p["kv25"]["sham"]["quantity"] == p["32"]["other"]["quantity"],
        "timing swap not paired",
    )
    lines.append(f"Timing transfer, {old} to {good} of {n}. Gained {w}, lost {l}.")
    for k, row in r["rotation"].items():
        s, t = row["scores"], row["events"]
        n = t["total"]
        need(
            s["total"] == n
            and t["output"] == s["correct"] == t["supported"] + t["alternative"]
            and 2 * s["both"] <= s["correct"] <= n // 2 + s["both"],
            "spatial score",
        )
        need(
            t["events"] == len(t["intact"]) == len(t["weak"]) == len(t["per_step"])
            and t["complete"] == t["intact"][-1]
            and t["supported"] <= t["complete"]
            and t["last_correct"] == t["per_step"][-1],
            "transition counts",
        )
        for a1, b, c in zip(t["per_step"], t["intact"], t["weak"], strict=True):
            need(0 <= b <= a1 <= n and 0 <= c <= n, "bad partial path")
        for v in row["observations"].values():
            need(
                v["n"] == n and 0 <= v["correct"] <= n and 0 <= v["paired"] * 2 <= v["correct"],
                "tap count",
            )
    v = r["rotation"]["interference"]["events"]
    lines.append(
        f"Spatial interference, {v['output']} correct of {v['total']}. {v['supported']} also followed the measured path."
    )


def relay(r, lines):
    need(r["self_equal"], "failed relay control")
    for k, v in r["census"].items():
        count = v["trajectory"]
        n = v["n"]
        need(len(count) == 8 and sum(count.values()) == n, "bad trajectory")
        for i, name in enumerate(["early", "late", "final"]):
            need(sum(t for bits, t in count.items() if bits[i] == "1") == v[name], "relay sum")
        for i, name in enumerate(["early", "late"]):
            need(
                sum(t for bits, t in count.items() if bits[i] == "1" and bits[2] == "0")
                == v[name + "_right_final_wrong"]
                and sum(t for bits, t in count.items() if bits[i] == "0" and bits[2] == "1")
                == v[name + "_rescued"]
                and v["repeated_" + name] + v["other_than_" + name] + v[name + "_right_final_wrong"]
                == n - v["final"],
                "relay decisions",
            )
        need(
            0
            <= v["same_mistake_throughout"]
            <= min(count["000"], v["repeated_early"], v["repeated_late"]),
            "bad identity count",
        )
        z = r["exchange"][k]
        for site in ["cross", "native", "readers"]:
            need(z[site]["n"] == n, "exchange group")
            for entry in ["cross", "sham"]:
                m = z[site][entry]
                for name in ["signal", "output"]:
                    need(
                        0 <= m["followed_" + name] <= min(m["eligible_" + name], m["changed"]) <= n,
                        "exchange denominator",
                    )
        e = z["sibling"]
        need(
            e["n"] == n and e["followed"] <= min(e["eligible"], e["changed"]) <= n, "speech control"
        )
        need(
            z["both_vs_native"] == 0
            and z["cross"] == z["native"]
            and z["readers"]["cross"]["changed"] == 0,
            "reader and ordinary path split",
        )
    q = r["exchange"]["all"]["cross"]
    need(
        q["n"] == 2000 and q["cross"]["changed"] == 1644 and q["sham"]["changed"] == 241,
        "relay count",
    )
    need(
        all(z["same_picks"] and not z["same_logits"] for z in r["paired"].values()),
        "relay score comparison",
    )
    lines.append(
        f"Relay, {q['cross']['changed']} changed decisions across categories and {q['sham']['changed']} within categories, out of {q['n']}."
    )


def language(r, lines):
    a, b = [r[k + "_reading"] for k in ("parent", "child")]
    need(
        a["rows"] == b["rows"]
        and a["scored"] == b["scored"]
        and a["correct"] == b["prior"]
        and b["prior"] + b["new"] - b["lost"] == b["correct"]
        and b["new"] + b["lost"] <= b["changed"] <= a["scored"],
        "reading scores",
    )
    lines.append(
        f"Reading, {a['correct']} to {b['correct']} of {a['scored']}. Gained {b['new']}, lost {b['lost']}."
    )


def guards(r, lines):
    need(
        set(r)
        == {"code", "free", "repeat", "purpose", "graft", "calctune", "passages", "validation"},
        "missing guards",
    )
    for key, t in r.items():
        if key in ("free", "repeat"):
            for item in t.values():
                gains(item)
        elif key == "code":
            a = t["results"]
            gains(a)
            need(
                sum(t["outcomes"].values()) == a["n"]
                and t["outcomes"].get("passed", 0) == a["now"],
                "code controls",
            )
            lines.append(
                f"Code, {a['now']} passes of {a['n']}. {a['gained']} gains and {a['lost']} losses."
            )
        elif "saturated" in t:
            grade(t["result"])
            need(t["saturated"] + t["risk"] <= t["result"]["total"], "guard saturation")
        else:
            need(
                0 <= t["hits"] <= t["scored"] <= t["rows"]
                and t["missing"] + t["new"] <= t["different"] <= t["rows"],
                "bad guard score",
            )


def speed(r, lines):
    h = r["environment"]
    need(h["real"] is True and h["threads"] == 4 and h["repeat"] == 5, "anchor benchmark settings")
    ratios = []
    for x in r["anchors"]:
        for field in ("before_ns", "after_ns", "warm_ns", "current_serial_ns"):
            v = x[field]
            counts(v, h["repeat"])
            need(min(v) > 0, "invalid anchor runtime")
        a, b, c, d = (
            median(x[f]) for f in ("before_ns", "after_ns", "warm_ns", "current_serial_ns")
        )
        need(
            math.isclose(a / b, x["speed"])
            and math.isclose(a / c, x["warm_speed"])
            and math.isclose(min(x["before_ns"]) / max(x["after_ns"]), x["conservative"]),
            "timing ratio",
        )
        need(0 <= x["after"]["relative"] < 1.0e-6, "packed error")
        ratios.append((a / b, d / b))
    need(len(ratios) == 6, "anchor workload count")
    for key, label in enumerate(["v206", "v207 serial"]):
        lines.append(
            f"Packed solver against {label}, median speed ratios "
            + ", ".join(f"{pair[key]:.2f}x" for pair in ratios)
            + "."
        )
    for z in r["joint"]:
        need(
            z["choices"] == 4 ** z["columns"]
            and len(z["scores"]) == 3
            and len(set(z["scores"])) == 1,
            "joint optimum",
        )
        for v in z["times"].values():
            need(len(v) == z["repeats"] and min(v) > 0, "joint times")
    for z in (r["joint"][0], r["joint"][-1]):
        a, b, c = [median(z["times"][key]) for key in ("dense", "precomputed", "joint")]
        lines.append(
            f"Joint search on {z['choices']:,} assignments, {1000 * c:.3f} ms. {b / c:.2f}x versus vectorized and {a / c:.2f}x versus dense."
        )
    gpu = r["head"]
    need(
        len(gpu["timings"]) == len(gpu["errors"]) == 5
        and gpu["host_checks"] == 6
        and all(e["changed"] == e["correct_changes"] == 0 for e in gpu["errors"]),
        "head replay",
    )
    a, b = map(median, zip(*gpu["timings"], strict=True))
    need(a > 0 and b > 0 and gpu["capture_ms"] > 0, "GPU timings")
    lines.append(
        f"Fixed head, {gpu['cases'] * gpu['candidates']:,} comparisons. {a / b:.2f}x warm and {a / (b + gpu['capture_ms']):.2f}x including capture."
    )
    q = r["repeat_queries"]["ridgeindex"]
    base, alternative, check = [median(q[k]["runs"]) for k in ("full", "binary", "index_checked")]
    lines.append(
        f"Repeated lookup, {base / check:.2f}x versus full and {alternative / check:.2f}x versus binary."
    )


def recovery(data, all_results, lines):
    # The four bits describe the reference, initial edit, low-rank
    # recurrent modulation and the augmented energy gate, in that order.
    tables = {}
    for key in ("text", "external"):
        table = data[key]
        n = table["n"]
        counts(table["paths"], 16)
        need(
            sum(table["paths"]) == n and len(table["hits"]) == len(table["changes"]) == 4,
            "recovery cohort size",
        )

        def total(i, j, test):
            return sum(
                q
                for b, q in enumerate(table["paths"])
                if test(bool(b & (8 >> i)), bool(b & (8 >> j)))
            )

        for i in range(4):
            counts(table["changes"][i], 4)
            need(
                total(i, i, lambda a, b: a) == table["hits"][i] and table["changes"][i][i] == 0,
                "recovery outcomes",
            )
            for j in range(4):
                x = table["changes"][i][j]
                need(
                    x == table["changes"][j][i] and total(i, j, lambda a, b: a != b) <= x <= n,
                    "recovery switches",
                )

        def delta(i, j):
            return (total(i, j, lambda a, b: b and not a), total(i, j, lambda a, b: a and not b))

        tables[key] = [delta(0, i) for i in range(4)]
        if key == "text":
            a, b, c, d = table["hits"]
            earlier = all_results["language"]
            need(
                a == earlier["parent_reading"]["correct"]
                and b == earlier["child_reading"]["correct"]
                and c == d
                and table["changes"][2][3] == 0
                and table["nll"][2] == table["nll"][3]
                and tables[key][3] == (22, 16),
                "inconsistent language effects",
            )
            fixed = sum(
                x for mask, x in enumerate(table["paths"]) if mask & 8 and not mask & 4 and mask & 1
            )
            held = sum(
                x for mask, x in enumerate(table["paths"]) if not mask & 8 and mask & 4 and mask & 1
            )
            need((fixed, held) == (467, 10), "incorrect language rescue")
            lines.append(
                f"Later replay, {fixed} earlier losses recovered. Kept {held} original gains. Relative to the host, gained 22 and lost 16."
            )
        else:
            need(
                tables[key][1] == (1733, 224)
                and delta(1, 2) == (2, 16)
                and table["changes"][1][3] == 0,
                "unexpected sensory drift",
            )
    for name, p in data["profiles"].items():
        need(
            p["count"] == 1512
            and p["hits"] == 643 + p["gains"] - p["lost"]
            and p["gains"] + p["lost"] <= p["changed"] <= p["count"],
            "profile totals",
        )
    bound = data["norm"]
    need(
        bound["previous_rows"] == 6
        and bound["width"] == 50
        and bound["added_rows"] == 50
        and bound["minimum"] > bound["required"] > 0
        and 0 < bound["measured_radius"] < bound["requested_radius"]
        and math.isclose(bound["requested_radius"] * 16, bound["smallest_live"])
        and data["rotated"] == [0, 2000],
        "invalid energy bound",
    )
    for k in ("first", "second"):
        x = data[k]
        need(
            x["shape"] == [36, 1, 17, 36] and x["recovered"] == 4 and x["full"] and not x["active"],
            "incorrect recovery grade",
        )
    for k, z in data["checks"].items():
        need(
            z["n"] == z["same"] == z["margins"] == (5928 if k.startswith("retained") else 8000)
            and z["correct"] <= z["same"]
            and data["use"][k]["full"] == z["n"],
            "replayed sensory choices or margins",
        )
    counts_seen = {}
    for k, r in data["use"].items():
        need(
            r["invalid"] == 0
            and r["exposed"] == r["full"] + r["absent"]
            and r["full"] == r["prior_full"] + r["extra_full"] == r["nonzero_energy"]
            and r["prior_absent"] + r["prior_full"] <= r["exposed"],
            "bad detector counts",
        )
        if "up" not in r:
            continue
        counts_seen[k] = 0
        for layer, x in r["up"].items():
            need(
                x["invalid"] == 0
                and x["observed"] == r["exposed"] * (32 if layer == "34" else 574 * 2)
                and 0 <= x["after"] <= x["before"] <= x["observed"]
                and x["before"] == x["after"] + x["rounded"]
                and x["rounded"] <= x["changed"] <= x["observed"],
                "up projection tally",
            )
            counts_seen[k] += x["rounded"]
    need(
        counts_seen["reading"] == 289381
        and counts_seen["external_113"] == 0
        and data["floor"] == 1 / 16384,
        "attenuation counts",
    )
    lines.append(
        "Augmented detector, 8,000 identical sensory choices and margins in each of two replays. All 5,928 familiar choices and margins kept in one replay."
    )


def repeated(data, lines):
    panel = data["outcomes"]
    for name, q in panel.items():
        for field in ("controls", "numbers"):
            counts(q[field]["grades"], 3)
            need(
                sum(q[field]["grades"]) == 120 and 0 <= q[field]["signals"] <= 120,
                "request repeat totals",
            )
    for base in ("host", "primary"):
        source = data["repeat"][base]
        bins = source["frequencies"]
        counts(bins, 27)

        def count(f):
            return sum(v for i, v in enumerate(bins) if f(i % 3, (i // 3) % 3, i // 9))

        for j, identity in enumerate((base, "limited", "shuffled")):
            marginal = [
                sum(v for i, v in enumerate(bins) if (i // (3**j)) % 3 == q) for q in (2, 1, 0)
            ]
            need(marginal == panel[identity]["controls"]["grades"], "order-dependent grade count")
        need(
            source["risks"] == count(lambda a, b, c: a == 2 and (b != 2 or c != 2))
            and source["gains"] == count(lambda a, b, c: a != 2 and b == c == 2)
            and source["fixed_loss"] == count(lambda a, b, c: a == 2 and b == c == 1)
            and source["fixed_gain"] == count(lambda a, b, c: a == 1 and b == c == 2)
            and source["unstable"] == count(lambda a, b, c: b != c)
            and 0 <= source["none"] <= source["risks"],
            "repeated controls",
        )
    need(
        data["familiar"] == 5928
        and panel["limited"]["numbers"]["grades"]
        == panel["shuffled"]["numbers"]["grades"]
        == [120, 0, 0],
        "repeat loss on calibration or numbers",
    )
    for k, t in data["previous"].items():
        counts(t["numbers"], 3)
        need(
            max(t["numbers"]) <= t["pairs"]
            and 0 <= t["opened"] <= t["pairs"]
            and t["numbers"][1] - t["previous"] <= t["numbers"][2],
            "loss and numeric totals",
        )
        votes = []
        for source in ("against_host", "against_primary"):
            v = t[source]
            need(
                len(v) == 3 and sum(map(sum, v)) == t["graded"] <= t["pairs"],
                "incorrect control size",
            )
            for z in v:
                counts(z, 3)
            votes.append(list(map(sum, zip(*v))))
        need(votes[0] == votes[1], "control grades disagree")
    r = data["repeat"]["primary"]
    lines.append(
        f"New controls against the first edit, {r['fixed_gain']} consistent recoveries, {r['risks']} at risk, {r['unstable']} changed grade on repeat."
    )


def motion(data, lines):
    need(set(data) == {"calibration", "difficult"}, "missing motion environment")
    for name, q in data.items():
        n = q["pairs"] * 2
        size, inside = q["pixels"], q["changed"]
        need(n == 312 and size == n * 98 * 98 and 0 < inside < size, "frame count")
        paths = q["scores"]
        need(
            set(paths) == {"live", "stream", "clone", "now", "swap", "cut", "cross"},
            "missing intervention",
        )
        for k, a in paths.items():
            need(
                0 <= a["correct"] + a["opposite"] <= a["confident"] <= n
                and min(a["camera"], a["last"]) >= 0,
                "direction counts",
            )
            if k in ("live", "stream", "clone"):
                need(a["correct"] == n and a["camera"] == 0, "replayed directions")
            if k in ("cut", "cross"):
                need(a["confident"] == 0, "signal survived cut")
        need(
            paths["live"] == paths["clone"]
            and paths["swap"]["opposite"] == n
            and paths["swap"]["camera"] > 0
            and paths["cut"]["camera"] == 0
            and paths["cross"]["camera"] > 0
            and paths["cross"]["last"] == 0,
            "motion controls",
        )
        v = q["reconstruction"]
        for k in ("prediction", "held", "present"):
            j = v[k]
            need(
                0 <= j["inside"] <= min(inside, j["whole"])
                and j["whole"] <= size
                and math.isclose(j["rmse"], math.sqrt(j["whole"] / size))
                and math.isclose(j["changed_rmse"], math.sqrt(j["inside"] / inside)),
                "reconstruction error",
            )
        lines.append(
            f"Motion {name}, {paths['live']['correct']} of {n} directions. Changed pixel RMSE {v['prediction']['changed_rmse']:.4f}, repeating present {v['present']['changed_rmse']:.4f}."
        )


def trace(r, stages, lines):
    order = (
        [(k, 1) for k in range(28)]
        + [(k, 2) for k in range(8, 28)]
        + [(k, 1) for k in range(28, 36)]
    )
    need(
        len(order) == r["events"] and r["start"] == [9, 1] and r["transmitted"] == 0,
        "unexpected trace origin",
    )
    for side in ("before", "after"):
        z = r[side]
        need(
            [v["width"] for v in z] == [36, 1, 17, 36]
            and all(v["preference"] * (1 if side == "after" else -1) > 0 for v in z),
            "answer drift",
        )
    positions = []
    for t in r["trials"]:
        positions.append(order.index(tuple(t["location"])))
        need(
            t["reciprocal"] == (t["forward"] and t["reverse"])
            and not t["third"]
            and t["forward"] == (t["original"] > 0)
            and t["reverse"] == (t["updated"] < 0),
            "mislabeled swap",
        )
    need(
        positions == sorted(set(positions))
        and r["other"] == 0
        and r["complete"] == sum(t["reciprocal"] for t in r["trials"]),
        "invalid swap counts",
    )
    a, b = [sum(v[k] for v in r["trials"]) for k in ("forward", "reverse")]
    need((len(positions), a, b, r["complete"]) == (19, 9, 6, 6), "boundary totals")
    need(
        len(stages) == 12
        and stages["host"]["count"] == 1512
        and stages["bank34"]["hits"] == stages["complete"]["hits"],
        "stage count",
    )
    for name, k in stages.items():
        need(k["count"] == 1512 and k["loss"] >= 0, "bad reading trial")
        if name != "host":
            need(
                k["hits"] == stages["host"]["hits"] + k["gains"] - k["lost"]
                and 0 <= k["gains"] + k["lost"] <= k["changed"] <= k["different"] <= 1512,
                "incremental scores",
            )
    lines.append(
        f"One loss, {r['complete']} reciprocal transfers at {len(positions)} sampled points, first divergence at layer {r['start'][0]}."
    )


def verify(data, *, complete=True):
    numbers(data)
    need(data["schema"] == 207, "unknown record")
    out = []
    media(data["media"], out)
    questions(data, out)
    hardware(data, out)
    time_and_space(data, out)
    relay(data["relay"], out)
    language(data["language"], out)
    if complete or "guard" in data:
        guards(data["guard"], out)
        repeated(data["retry"], out)
        recovery(data["recovery"], data, out)
        motion(data["motion"], out)
        trace(data["boundaries"], data["incremental"], out)
    speed(data["performance"], out)
    return out


if __name__ == "__main__":
    lines = verify(read(HERE / "frontier.json"))
    print("Verified aggregate relationships. No model inference was performed.")
    for line in lines:
        print(line)
