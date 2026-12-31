"""Paired text-only inference questions and paired-effect intervals. Requires only Python."""

import random
from itertools import permutations

OBJECTS = (
    "plane",
    "car",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)
SOUNDS = {
    "cat": "a meow",
    "dog": "a bark",
    "frog": "a croak",
    "horse": "a neigh",
    "bird": "a chirp",
}


def problems(seed, per_task=28):
    """Each premise gets two opposing queries. No images, audio, hidden tags or answer choices."""
    if type(per_task) is not int or not 1 <= per_task <= 60:
        raise ValueError("use 1 to 60 pairs per task")
    rng = random.Random(seed)
    rows = []
    for kind in ("spatial", "sound", "turn"):
        items = SOUNDS.keys() if kind == "sound" else OBJECTS
        sequences = rng.sample(list(permutations(items, 3)), per_task)
        for order in sequences:
            a, b, c = order
            if kind == "turn":
                premise = f"From the front, three models stand in a row. From left to right they are a {a}, a {b} and a {c}. You walk around to the back and face them."
                asks = ["right", "left"]
                question = "Which model is now on your {}?"
            else:
                asks = ["left", "right"] if kind == "spatial" else ["first", "last"]
                question = (
                    "Which object is farthest to the {}?"
                    if kind == "spatial"
                    else "Which animal made the {} sound?"
                )
                sentences = []
                for x, y in [(a, b), (b, c)]:
                    rev = bool(rng.getrandbits(1))
                    if rev:
                        x, y = y, x
                    if kind == "spatial":
                        d = "right" if rev else "left"
                        sentences.append(f"The {x} is to the {d} of the {y}.")
                    else:
                        d = "after" if rev else "before"
                        sentences.append(
                            f"{SOUNDS[x].capitalize()} came {d} {SOUNDS[y]}."
                        )
                rng.shuffle(sentences)
                premise = " ".join(sentences)
            queries = list(zip(asks, (a, c)))
            rng.shuffle(queries)
            for ask, answer in queries:
                rows.append(
                    dict(
                        kind=kind,
                        pair=len(rows) // 2,
                        premise=premise,
                        question=question.format(ask),
                        truth=answer,
                        options=sorted(order),
                    )
                )
    return rows


def paired_effect(reference, trial, truth, groups, *, draws=3000, seed=205):
    """Return a paired bootstrap in percentage points with whole input clusters resampled."""
    if (
        not (len(reference) == len(trial) == len(truth) == len(groups) > 0)
        or type(draws) is not int
        or draws < 100
    ):
        raise ValueError("aligned observations and at least 100 draws required")
    bins = {}
    won = []
    lost = []
    before = after = 0
    for i, (a, b, y, k) in enumerate(zip(reference, trial, truth, groups)):
        v = int(a == y)
        w = int(b == y)
        before += v
        after += w
        if v > w:
            lost.append(i)
        elif w > v:
            won.append(i)
        group = bins.setdefault(k, [0, 0])
        group[0] += w - v
        group[1] += 1
    if len(bins) < 2:
        raise ValueError("at least two distinct groups required")
    population = list(bins.values())
    rng = random.Random(seed)

    def resample():
        z = rng.choices(population, k=len(population))
        return 100 * sum(v[0] for v in z) / sum(v[1] for v in z)

    values = sorted(resample() for _ in range(draws))
    return dict(
        n=len(truth),
        groups=len(bins),
        before=before,
        after=after,
        gained=won,
        lost=lost,
        points=round(100 * (after - before) / len(truth), 3),
        interval=[round(values[int(k * draws)], 3) for k in [0.025, 0.975]],
    )
