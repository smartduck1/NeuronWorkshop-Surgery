"""Stress the weakest retained answer before measuring the full development panel."""

from pathlib import Path
import itertools, random
from wsp_counterexample import design, write, read
from wsp_search import coordinates, normalize


def generate(root, n=340):
    if not 2 <= n <= 1000:
        raise ValueError("expected 2 to 1000 proposals")
    choices = read(root / "scans/disputes.json")["variants"]
    seeds = [
        choices[2],
        choices[0],
        "am28to29",
        *read(root / "plans/champions.json")[0]["profiles"],
    ]
    bank = list(map(coordinates, seeds))
    before = set(choices)
    proposed = []

    def add(bits):
        p = normalize(bits)
        if p not in before:
            proposed.append(p)
            before.add(p)

    rng = random.Random(480209)
    for x in bank:
        for i in range(36):
            v = list(x)
            v[i] ^= 1
            add(v)
    for i, j in itertools.combinations(range(4), 2):
        for op in (min, max, lambda a, b: a ^ b):
            add(tuple(op(a, b) for a, b in zip(bank[i], bank[j])))
    # Alternate small deletions with recombination under C7. Controls are excluded from ranking by their actual failures.
    while len(proposed) < n - 2:
        x = rng.choice(bank)
        if rng.random() < 0.45:
            v = list(x)
            for i in rng.sample(range(36), rng.randint(2, 5)):
                v[i] ^= 1
        else:
            y = rng.choice(bank + [(0,) * 36, (0,) * 36])
            v = [a if rng.random() < 0.5 else b for a, b in zip(x, y)]
        add(v)
    return list(dict.fromkeys(["full", choices[2]] + proposed))[:n]


if __name__ == "__main__":
    r = Path.cwd()
    data = design(r, generate(r), True)
    write(r / "scans/bridge.json", data)
    print(len(data["variants"]), data["questions"])
