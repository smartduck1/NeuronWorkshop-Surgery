"""Map one- and two-group changes around the rare joint pass from the second screen."""

from pathlib import Path
import itertools, random
from wsp_counterexample import replay, design, write
from wsp_search import normalize, coordinates
from wsp_verdict import require, read


def mutations(name, excluded=(), limit=490):
    base = coordinates(name)
    result = [name]
    rng = random.Random(128734)
    blocked = set(excluded)
    for size in (1, 2):
        choices = list(itertools.combinations(range(36), size))
        rng.shuffle(choices)
        # Test all single edits, then sample both additions and removals without replacement.
        for group in choices:
            b = list(base)
            for j in group:
                b[j] ^= 1
            key = normalize(b)
            if key not in blocked:
                result.append(key)
    return result[:limit]


def plan(root):
    data = replay(root, "disputes")
    rare = [
        k
        for k in data["ranked"]
        if not k["missing"] and not k["priority_failures"] and "new_binary3" not in k["losses"]
    ]
    require(len(rare) == 1, "need exactly one jointly successful parent")
    existing = read(root / "scans/bridge.json")["variants"]
    return design(root, mutations(rare[0]["name"], existing), True)


if __name__ == "__main__":
    root = Path.cwd()
    data = plan(root)
    write(root / "scans/rescue.json", data)
    print(len(data["variants"]), data["variants"][0])
