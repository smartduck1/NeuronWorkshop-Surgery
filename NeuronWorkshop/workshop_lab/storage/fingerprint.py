"""Select a small distinguishing panel of stable grades for known checkpoints.

Use design(ids, codes) on a development panel. Give diagnose its result and a
string of observed grades, with '?' for missing items. This is a behavioral
check among the listed candidates. Use file hashes to verify model identity.
"""
from __future__ import annotations

from itertools import combinations

from workshop_core.common import as_int, name_ok, require


def distance(a, b):
    """Count disagreements on equal-length sequences."""
    return sum(x != y for x, y in zip(a, b, strict=True))


def _matrix(ids, codes):
    require(type(ids) in (tuple, list) and ids, "Choose a nonempty ordered list of case IDs")
    for name in ids:
        name_ok(name)
    require(len(set(ids)) == len(ids), "Duplicate case ID")
    require(type(codes) is dict and len(codes) >= 2, "Use at least two checkpoints")
    for key, seq in codes.items():
        name_ok(key)
        require(isinstance(seq, str) and len(seq) == len(ids) and not set(seq) - set("01"),
                "Need a stable binary grade per case for " + key)


def design(ids, codes, *, errors=0, erasures=0, nodes=100000):
    """Distinguish known grade patterns despite up to errors flips and erasures missing cases.

    Every pair needs at least 2*errors + erasures + 1 differences. Interchangeable
    questions are grouped. A greedy pass builds a feasible subset, followed by a
    bounded exact search. Check optimal before describing the panel as minimum.
    Budgets count individual cases. Correlated failures can exceed the budget.
    """
    _matrix(ids, codes)
    target = 2 * as_int(errors) + as_int(erasures) + 1
    as_int(nodes)
    require(target <= len(ids), "Panel is too short for this error budget")
    names = list(codes)
    columns = {}
    # Precompute column partitions up to bit inversion. A partition and its
    # complement distinguish exactly the same checkpoint pairs.
    groups = {}
    for i, values in enumerate(zip(*codes.values(), strict=True)):
        column = tuple(v != values[0] for v in values)
        if any(column):
            group = groups.setdefault(column, [])
            if len(group) < target:
                group.append(i)
    pairs = len(codes) * (len(codes) - 1) // 2
    counts = [0] * pairs
    for col, group in groups.items():
        mask = 0
        for j, (left, right) in enumerate(combinations(col, 2)):
            if left != right:
                mask |= 1 << j
                counts[j] += len(group)
        columns[mask] = group
    for n, (left, right) in zip(counts, combinations(names, 2), strict=True):
        require(n >= target, f"Need {target} different grades for {left} and {right}. Found {n}")
    # need[j] has a set bit per pair requiring at least j+1 more disagreements.
    all_pairs = (1 << pairs) - 1
    initial = (all_pairs,) * target

    def add(need, col):
        return tuple((mask & ~col) | follow
                     for mask, follow in zip(need, need[1:] + (0,), strict=True))

    def lower(need, maximum):
        return max(sum(bool(mask) for mask in need),
                   (sum(mask.bit_count() for mask in need) + maximum - 1) // maximum)

    capacities = {key: len(group) for key, group in columns.items()}
    need = initial
    greedy = []
    while need[0]:
        col = max((c for c in columns if capacities[c]), key=lambda c: (c & need[0]).bit_count())
        capacities[col] -= 1
        greedy.append(col)
        need = add(need, col)
    count_order = list(dict.fromkeys(greedy + sorted(columns, key=int.bit_count, reverse=True)))
    max_size = max(c.bit_count() for c in columns)
    # Deleting any target-1 positions must leave distinct binary strings.
    bound = max((len(codes) - 1).bit_length() + target - 1, lower(initial, max_size))
    order = []
    jump = []
    for col in count_order:
        positions = columns[col]
        jump.extend([len(order) + len(positions)] * len(positions))
        order.extend([col] * len(positions))

    best = tuple(greedy)
    seen = {}
    stack = [(0, initial, ())]
    visited = 0
    while stack and visited < nodes and len(best) > bound:
        offset, need, taken = stack.pop()
        visited += 1
        if not need[0]:
            if len(taken) < len(best):
                best = taken
            continue
        if (offset == len(order) or len(taken) + lower(need, max_size) >= len(best)
                or len(order) - offset < sum(bool(v) for v in need)):
            continue
        key = (offset, need)
        if seen.get(key, len(order) + 1) <= len(taken):
            continue
        seen[key] = len(taken)
        col = order[offset]
        stack.append((jump[offset], need, taken))
        if need[0] & col:
            stack.append((offset + 1, add(need, col), taken + (col,)))

    used = {k: 0 for k in columns}
    selected = []
    for col in best:
        selected.append(columns[col][used[col]])
        used[col] += 1
    selected.sort()
    compact = {k: "".join(code[i] for i in selected) for k, code in codes.items()}
    d = min(distance(a, b) for a, b in combinations(compact.values(), 2))
    require(d >= target, "Invalid panel separation")
    proven = len(best) == bound or not stack
    return dict(type="workshop.signature.v1", ids=[ids[i] for i in selected],
                indices=selected, codes=compact, minimum_distance=d, errors=errors, erasures=erasures,
                candidates=len(ids), optimal=proven, lower_bound=len(best) if proven else bound,
                explored=visited)


def diagnose(data, bits):
    """Report only a unique reference inside the error budget. Include the next useful case.

    If two codes could both produce the observations under the assumed error
    budget, even a uniquely nearest code is inconclusive. Extra missing values
    can weaken the worst-case correction guarantee.
    """
    ids, codes = data["ids"], data["codes"]
    _matrix(ids, codes)
    errors = as_int(data["errors"])
    erasures = as_int(data.get("erasures", 0))
    require(isinstance(bits, str) and len(bits) == len(ids) and not set(bits) - set("01?"),
            "Use 1 correct, 0 wrong or ? unavailable")
    d = min(distance(a, b) for a, b in combinations(codes.values(), 2))
    require(d == as_int(data["minimum_distance"]) and d > 2 * errors + erasures,
            "Bad separation certificate")
    scores = {m: sum(a != b and b != "?" for a, b in zip(code, bits, strict=True))
              for m, code in codes.items()}
    best = min(scores.values())
    closest = sorted(k for k, v in scores.items() if v == best)
    possible = sorted(k for k, v in scores.items() if v <= errors)
    missing = bits.count("?")
    match = possible[0] if len(possible) == 1 else None
    next_case = None
    if len(possible) > 1 and missing:
        def rank(i):
            ones = sum(codes[key][i] == "1" for key in possible)
            bound = [codes[key][i] for key in possible if scores[key] == errors]
            # Prefer eliminating candidates in the worst case. Break ties
            # by how evenly the question splits all remaining possibilities.
            return (min(bound.count("0"), bound.count("1")),
                    min(ones, len(possible)-ones), -i)
        selected = max((i for i, b in enumerate(bits) if b == "?"), key=rank)
        if rank(selected)[1]:
            next_case = ids[selected]
    return dict(match=match, status="consistent" if match else "inconclusive", closest=closest,
                errors=best, missing=missing, distances=scores, possible=possible,
                guaranteed=bool(match and 2 * errors + missing < d), next_case=next_case)


def _observe(path, runner, panel, ids):
    from workshop_core.evaluation import observe, _rows, panel_spec

    panel = panel_spec(panel)
    grades = {key: set() for key in ids}
    order = [(n, rep) for n in panel["batches"] for rep in range(panel["repeats"])]
    for (n, rep), record in zip(order, observe(path, runner, panel), strict=True):
        rows = _rows(panel, runner.identity, n, rep, record)
        for key in ids:
            grades[key].add(rows[key]["ok"])
    return "".join("1" if g == {True} else "0" if g == {False} else "?" for g in grades.values())


def identify(project, data, runner, *, revision="base", scratch=None):
    """Replay a verified probe panel on a fresh model copy. Ignore inconsistent grades.

    A match is a behavioral result among known versions and can be coincidental.
    Include other cases and compare file hashes for actual release verification.
    """
    from workshop_core.resident import checkout

    require(data.get("verified") is True and data.get("type") == "workshop.signature.v1",
            "Use a compact panel verified against every reference")
    require(data["runtime"] == runner.identity, "Runtime differs from reference")
    panel = data["panel"]
    require(panel.get("split") in ("train", "validation")
            and set(data["ids"]) <= {row["id"] for row in panel["cases"]},
            "Mismatched probe panel")
    diagnose(data, "?" * len(data["ids"]))
    with checkout(project, revision, scratch=scratch) as path:
        bits = _observe(path, runner, panel, data["ids"])
    require(data["runtime"] == runner.identity, "Runtime changed")
    return dict(diagnose(data, bits), observed=bits, scope="behavior among listed references")


__all__ = ["distance", "design", "diagnose", "identify"]
