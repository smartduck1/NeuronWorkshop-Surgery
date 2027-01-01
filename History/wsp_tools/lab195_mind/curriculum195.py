"""Offline teacher and sealed splits. No class or desired locations are passed to the model at inference."""

from base195 import *
import numpy as np

SEEDS = [71771, 71772, 71773]


def language_sets():
    # Fourteen expressions per relation in the fit. Distinct wordings at evaluation.
    parts = [
        (
            "from left to right",
            "in a horizontal row, starting on the left",
            [
                "Begin on the left. Continue horizontally to the right.",
                "A level line from left toward right.",
                "The first goes on the left and the last goes on the right.",
                "Make a row that reads left to right.",
            ],
        ),
        (
            "from right to left",
            "in a horizontal row, starting on the right",
            [
                "Start on the right. Move horizontally toward the left.",
                "A level line from right toward left.",
                "The first goes on the right and the last goes on the left.",
                "Make a row that reads right to left.",
            ],
        ),
        (
            "from top to bottom",
            "in a vertical column, starting at the top",
            [
                "Begin high and move straight down.",
                "A single column in descending order.",
                "The first goes at the top and the last at the bottom.",
                "Stack them from top toward bottom.",
            ],
        ),
        (
            "from bottom to top",
            "in a vertical column, starting at the bottom",
            [
                "Begin low and move straight up.",
                "A single column in ascending order.",
                "The first goes at the bottom and the last at the top.",
                "Stack them from bottom toward top.",
            ],
        ),
        (
            "diagonally from upper left to lower right",
            "on a falling diagonal from top left to bottom right",
            [
                "Start high on the left. Continue down and right.",
                "Run southeast from the upper left.",
                "The first goes at top left and the last at bottom right.",
                "Arrange a descending diagonal starting on the left.",
            ],
        ),
        (
            "diagonally from lower left to upper right",
            "on a rising diagonal from bottom left to top right",
            [
                "Start low on the left. Continue up and right.",
                "Run northeast from the lower left.",
                "The first goes at bottom left and the last at top right.",
                "Arrange an ascending diagonal starting on the left.",
            ],
        ),
        (
            "in a triangle with the first at the top, second bottom left and third bottom right",
            "as an upright triangle, peak first and base left to right",
            [
                "Put one at the top and two across the bottom, left then right.",
                "Form a triangle pointing upward, starting with the peak.",
                "Top center first. Then bottom left and bottom right.",
                "A pyramid with its tip first and lower corners in reading order.",
            ],
        ),
        (
            "in a triangle with the first at the bottom, second top left and third top right",
            "as an inverted triangle, bottom point first and top left to right",
            [
                "Put one at the bottom and two across the top, left then right.",
                "Form a triangle pointing downward, starting with the tip.",
                "Bottom center first. Then top left and top right.",
                "An upside down pyramid with its lower tip first and upper corners in reading order.",
            ],
        ),
    ]
    out = [[], [], []]
    for k, (a, b, z) in enumerate(parts):
        for p in [
            "Place the objects",
            "Lay them out",
            "Arrange this trio",
            "Organize the symbols",
            "Set the figures",
            "Position all three",
            "Show the shapes",
        ]:
            out[0].extend([dict(text=p + " " + v + ".", group=k) for v in [a, b]])
        out[1].append(dict(text=z[0], group=k))
        out[2].extend(dict(text=t, group=k) for t in z[1:])
    return out


def generate(folder):
    folder.mkdir()
    sets = language_sets()
    temps = set()
    for rows in sets:
        for row in rows:
            need(row["text"] not in temps, "prompt repeated")
            temps.add(row["text"])
    write(folder / "phrases.json", sets)
    for i, (split, count) in enumerate(zip(["train", "dev", "new"], [112, 8, 24])):
        rng = np.random.default_rng(SEEDS[i])
        prompts = np.repeat(np.arange(count), [1, 12, 10][i])
        z = [sets[i][j]["group"] for j in prompts]
        # Two withheld colors per shape, disjoint from the Dory icon generation training set.
        shapes = np.array([rng.choice(12, 3, replace=False) for _ in z])
        colors = np.array(
            [
                [
                    (3 * s + 1 + 4 * rng.integers(2)) % 8
                    if i == 2
                    else rng.choice([u for u in range(8) if (u - 3 * s - 1) % 4])
                    for s in a
                ]
                for a in shapes
            ]
        )
        offset = rng.uniform(-1, 1, (len(z), 1, 2)) * np.array([0.215, 0.225])
        # The perturbation enters the hidden renderer only.
        with (folder / (split + ".npz")).open("xb") as f:
            np.savez(
                f,
                prompt=prompts,
                group=z,
                shape=shapes,
                color=colors,
                offset=offset.astype("float32"),
                size=rng.uniform(0.78, 1.14, (len(z), 3)).astype("float32"),
            )
    write(folder / "split.json", {k.name: sha(k) for k in folder.iterdir()})


if __name__ == "__main__":
    generate(Path(sys.argv[1]))
