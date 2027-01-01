from measure195 import rgb, margins, normalize
from base195 import *


def score(folder, out):
    seal = read(folder / "complete.json")
    need(
        seal["answers"] == sha(folder / "before_pixels.json")
        and seal["rules"] == sha(folder / "rules.json"),
        "not the sealed run",
    )
    n = read(folder / "rules.json")["per"]
    results = {}
    for j, entry in enumerate(read(folder / "before_pixels.json")):
        axis = entry["axis"]
        label = ("left", "right") if axis == 0 else ("top", "bottom")
        tag = entry["condition"] + ("_y" if axis else "_x")
        expected = []
        gaps = []
        for i in range(2 * n):
            distances = margins(rgb(folder / f"probe_{j * 2 * n + i}.png"))
            left, right = (
                distances[axis * 2 : axis * 2 + 2] if distances is not None else [0, 0]
            )
            expected.append(label[int(left > right)] if left != right else None)
            gaps.append(abs(left - right))
        valid = [i for i, y in enumerate(expected) if y]
        clear = [i for i, gap in enumerate(gaps) if gap > 8]
        pairs = [i for i in range(n) if expected[i] and expected[i + n]]
        changes = [i for i in pairs if expected[i] != expected[i + n]]
        equal = [i for i in pairs if expected[i] == expected[i + n]]
        data = []
        for raw in entry["answers"]:
            words = list(map(normalize, raw))

            def hits(ids):
                return sum(words[i] == expected[i] for i in ids)

            def both(ids):
                return sum(
                    words[i] == expected[i] and words[i + n] == expected[i + n]
                    for i in ids
                )

            data.append(
                dict(
                    valid=len(valid),
                    correct=hits(valid),
                    majority=max(expected.count(s) for s in label),
                    clear=len(clear),
                    clear_correct=hits(clear),
                    flips=len(changes),
                    flips_both=both(changes),
                    stable=len(equal),
                    stable_both=both(equal),
                )
            )
        results[tag] = dict(scores=data, expected=expected, margins=gaps)
        log(tag, data[0])
    write(
        out,
        dict(
            model=read(folder / "rules.json")["model"],
            source=sha(__file__),
            results=results,
        ),
    )


if __name__ == "__main__":
    score(*map(Path, sys.argv[1:]))
