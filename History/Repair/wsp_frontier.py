"""Map one-bit sensitivity and reduce edit size. Never impute an unobserved result."""

import argparse, random, itertools
from pathlib import Path
from wsp_scan import design, inspect
from wsp_deck import write
from wsp_search import normalize, coordinates, observations
from wsp_verdict import require, read


def neighbours(name):
    bits = coordinates(name)
    for j in range(len(bits)):
        v = list(bits)
        v[j] ^= 1
        yield normalize(v), "amo"[j % 3] + str(j // 3 + 28), "remove" if bits[j] else "add"


def parents(root):
    return ["am28to29", *read(root / "plans/champions.json")[0]["profiles"]]


def variants(anchors, seed=101):
    singles = [n for a in anchors for n, _, _ in neighbours(a)]
    # Remove pairs of reversions to look for redundant, mutually dependent changes.
    pairs = []
    for a in anchors:
        bits = coordinates(a)
        for i, j in itertools.combinations([i for i, b in enumerate(bits) if b], 2):
            v = list(bits)
            v[i] = v[j] = 0
            pairs.append(normalize(v))
    rng = random.Random(seed)
    rng.shuffle(pairs)
    return list(dict.fromkeys(anchors + singles + pairs))


def compare(reference, alternative):
    return dict(
        failed=[k for k, v in alternative.items() if not v and reference[k]],
        gained=[k for k, v in alternative.items() if v and not reference[k]],
        unknown=[k for k in reference if k not in alternative],
    )


def interactions(records, anchor):
    """Four measured corners, no fill-in after an early stop. Pattern is anchor, A, B, both."""
    trials = []
    removals = [(n, e) for n, e, d in neighbours(anchor) if d == "remove"]
    for (x, i), (y, j) in itertools.combinations(removals, 2):
        pair = normalize([a & b for a, b in zip(coordinates(x), coordinates(y))])
        if any(n not in records for n in (anchor, x, y, pair)):
            continue
        common = set.intersection(*(set(records[n]) for n in (anchor, x, y, pair)))
        cases = {
            k: "".join(str(records[n][k]) for n in (anchor, x, y, pair)) for k in sorted(common)
        }
        events = {
            k: t
            for k, t in cases.items()
            if t not in ("1111", "0000", "1010", "1100", "0101", "0011")
        }
        trials.append(dict(i=i, j=j, n=len(common), pair=pair, events=events))
    return trials


def frontier(root):
    data = inspect(root, "refine")
    anchors = parents(root)
    plan = read(root / "scans/refine.json")
    require(plan["variants"] == variants(anchors), "changed sensitivity plan")
    cold = observations(root, ["discovery", "twolayers", "champions"])
    from wsp_review import review
    import json

    index = {c["id"]: c for c in plan["items"]}
    records = {}
    for line in (root / "refine/q3scan/raw.jsonl").read_bytes().splitlines():
        r = json.loads(line)
        c = index[r["id"]]
        records.setdefault(c["variant"], {})[c["question"]] = int(
            review(c, r["answer"], r["done"].split()[5])[0]
        )
    changes = {}
    for a in anchors:
        changes[a] = [
            dict(variant=n, edit=e, action=d, **compare(records[a], records[n]))
            for n, e, d in neighbours(a)
        ]
    return dict(
        changes=changes,
        interactions={a: interactions(records, a) for a in anchors},
        disagreement={a: compare(cold[a], records[a]) for a in anchors},
        eligible=sorted(
            data["finalists"],
            key=lambda r: (len(r["guard_misses"]), -r["score"], r["swaps"], r["name"]),
        ),
    )


def validate_pairs(root, rt):
    from wsp_eval import load

    a = parents(root)[1]
    anchor = load(root, "champions", rt)["champions"][a]
    points = load(root, "corners", rt)["corners"]
    singles = {edit: n for n, edit, d in neighbours(a) if d == "remove"}
    out = []
    for other, k in [("m31", "python12"), ("m39", "equalkeys04")]:
        i, j = singles["m29"], singles[other]
        both = normalize([x & y for x, y in zip(coordinates(i), coordinates(j))])
        rows = [d[k] for d in (anchor, points[i], points[j], points[both])]
        out.append(
            dict(
                anchor=a,
                first="m29",
                second=other,
                key=k,
                prompt=rows[0]["prompt"],
                expected=rows[0]["expected"],
                answers=[r["answer"] for r in rows],
                grades=[r["ok"] for r in rows],
                names=[a, i, j, both],
            )
        )
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--plan", type=Path)
    a = ap.parse_args()
    root = Path.cwd()
    if a.plan:
        require(not a.plan.exists(), "will not replace plan")
        vs = variants(parents(root))
        write(a.plan, design(root, vs))
        print(len(vs), "experiments")
    else:
        f = frontier(root)
        print(f["disagreement"], f["eligible"][:5])
