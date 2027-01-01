"""Pixel-only checks, external to Dory. Never provide these functions or measurements to inference."""

from base195 import *
from inspect195 import Judge
from PIL import Image
import numpy as np
from scipy import ndimage as ndi


def rgb(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def margins(image):
    mask = image.max(2) > 255 * 0.49
    lab, _ = ndi.label(mask, structure=np.ones((3, 3)))
    active = np.bincount(lab.ravel()) >= 120
    active[0] = False
    y, x = np.nonzero(active[lab])
    if len(x) == 0:
        return None
    h, w = mask.shape
    return [int(x.min()), int(w - 1 - x.max()), int(y.min()), int(h - 1 - y.max())]


def normalize(s):
    return s.strip().casefold()


def qa(folder, out):
    record = read(folder / "words.json")
    n = len(read(folder / "details.json"))
    edges = [margins(rgb(folder / ("pair_" + str(i) + ".png"))) for i in range(n * 4)]
    edges.extend(
        margins(rgb(folder / f"steady{step}_{i}.png"))
        for step in [0, 2]
        for i in range(n)
    )
    results = {}
    for key, row in record.items():
        first = int(key.split("_")[0]) * 2
        names = ["left", "right", "top", "bottom"][first : first + 2]

        def target(v):
            if v is None:
                return None, 0
            a, b = v[first : first + 2]
            return (names[int(a > b)] if a != b else None), abs(a - b)

        expected, gaps = zip(*(target(v) for v in edges))
        labels = [normalize(x) for x in row["words"]]
        axis = int(key[0])

        def other(i, ax):
            return (i // n ^ (1 << ax)) * n + (i % n)

        reversed_batch = [labels[other(i, axis)] for i in range(4 * n)] + labels[
            4 * n :
        ]
        orthogonal = [labels[other(i, 1 - axis)] for i in range(4 * n)] + labels[
            4 * n :
        ]
        valid = [i for i, y in enumerate(expected) if y and i < 4 * n]
        clear = [i for i, v in enumerate(gaps) if v > 8 and i < 4 * n]
        clean = [i for i in range(4 * n, 6 * n) if expected[i]]
        flips = [
            (i, other(i, axis))
            for i in range(4 * n)
            if i < other(i, axis)
            and expected[i]
            and expected[other(i, axis)]
            and expected[i] != expected[other(i, axis)]
        ]

        def count(ids, p):
            return sum(expected[i] == p[i] for i in ids)

        def tally(ids):
            return dict(
                n=len(ids),
                live=count(ids, labels),
                reverse=count(ids, reversed_batch),
                orthogonal=count(ids, orthogonal),
                blank=count(ids, [normalize(row["blank"])] * (6 * n)),
                text=count(ids, [normalize(row["text_only"])] * (6 * n)),
                majority=max(sum(expected[i] == u for i in ids) for u in names),
            )

        r = dict(
            asked=row["ask"],
            total=4 * n,
            ties_or_empty=4 * n - len(valid),
            clean=tally(clean),
            valid=tally(valid),
            clear=tally(clear),
            invalid=sum(x not in names for x in labels[: 4 * n]),
            changed=len(flips),
            both=sum(
                labels[i] == expected[i] and labels[j] == expected[j] for i, j in flips
            ),
            actual=labels,
            expected=expected,
            margin_difference=gaps,
        )
        results[key] = r
        log(key, r["valid"], r["clear"], r["changed"], r["both"])
    write(out / "spatial.json", dict(margins=edges, answers=results))


def placements(folder, out):
    judge = Judge()
    details = read(folder / "details.json")
    recorded = read(folder / "layout.json")
    scores = {}
    for condition in ["steady", "drift"]:
        for step in [0, 2]:
            key = condition + str(step)
            results = []
            for i, row in enumerate(details):
                visible = judge(rgb(folder / f"{key}_{i}.png"))
                goal = (np.asarray(row["goal"]) + 1) * np.array([256, 192])
                predicted = (
                    np.asarray(recorded[condition + "_live"]["positions"][i][step]) + 1
                ) * np.array([256, 192])
                found = []
                coords = []
                errors = []
                deviations = []
                for s, g, p in zip(row["objects"], goal, predicted):
                    matching = [
                        a
                        for a in visible
                        if a["shape"] == s["shape"]
                        and a["color"] == s["color"]
                        and not a["edge"]
                    ]
                    found.append(len(matching) == 1)
                    if not found[-1]:
                        continue
                    v = matching[0]
                    point = np.array([v["x"], v["y"]])
                    coords.append(bool(np.abs((point - g) / [256, 192]).max() <= 0.16))
                    errors.append(float(np.linalg.norm(point - g)))
                    deviations.append(float(np.linalg.norm(point - p)))
                results.append(
                    dict(
                        matched=sum(found),
                        perfect=bool(all(found) and all(coords) and len(visible) == 3),
                        distance=errors,
                        deviation=deviations,
                        visible=visible,
                    )
                )
            scores[key] = dict(
                all_three=sum(r["perfect"] for r in results),
                matched=sum(r["matched"] for r in results),
                expected=len(results) * 3,
                median_offset=float(
                    np.median([e for r in results for e in r["deviation"]])
                ),
                rows=results,
            )
            log(key, {k: v for k, v in scores[key].items() if k != "rows"})
        a, b = [scores[condition + s]["rows"] for s in ["0", "2"]]
        scores[condition] = dict(
            wins=sum(y["perfect"] and not x["perfect"] for x, y in zip(a, b)),
            losses=sum(x["perfect"] and not y["perfect"] for x, y in zip(a, b)),
        )
    write(out / "pixels.json", scores)


def measure(folder, out):
    info = read(folder / "complete.json")
    need(
        info["state"] == sha(folder / "layout.json")
        and info["words"] == sha(folder / "words.json"),
        "modified run",
    )
    out.mkdir()
    qa(folder, out)
    placements(folder, out)
    write(
        out / "manifest.json",
        dict(
            inputs=sha(folder / "complete.json"),
            code=sha(__file__),
            qa=sha(out / "spatial.json"),
            images=sha(out / "pixels.json"),
        ),
    )


if __name__ == "__main__":
    measure(*map(Path, sys.argv[1:]))
