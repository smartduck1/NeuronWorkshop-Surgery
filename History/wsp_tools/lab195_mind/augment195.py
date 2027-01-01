"""Development-only language augmentation. Test briefs and illustrations are unchanged."""

from base195 import *
import numpy as np


def broaden(dest):
    old = WORK / "corpus"
    dest.mkdir()
    sets = read(old / "phrases.json")
    train = sets[0]
    for cls in range(8):
        if cls < 2:
            a, b = ("left", "right") if cls == 0 else ("right", "left")
            examples = [
                f"go {a} to {b}",
                f"start {a}, end {b}",
                f"work to the {b} across the page",
                f"{a} to {b} on one row",
                f"{a}, center, {b}",
                f"run horizontally toward the {b}",
                f"start at the {a} edge and move across",
                f"first on the {a}, next in the middle, last on the {b}",
                f"go straight {b}",
                f"one row with the first on the {a}",
                f"line them up across the page going {b}",
                f"place the first item at far {a}, finish far {b}",
                f"the line goes to the {b} from the {a}",
                f"draw a straight horizontal line toward the {b}",
                f"place items along a row from the {a}",
            ]
        elif cls < 4:
            a, b, d, v, e = (
                ("top", "bottom", "down", "descending", "high")
                if cls == 2
                else ("bottom", "top", "up", "ascending", "low")
            )
            examples = [
                f"go {a} to {b}",
                f"start {a}, end {b}",
                f"work {d} the page",
                f"{a} to {b} in one column",
                f"{a}, center, {b}",
                f"run vertically toward the {b}",
                f"start at the {a} edge and move {d}",
                f"first on the {a}, next in the middle, last on the {b}",
                f"go straight {d}",
                f"one column with the first on the {a}",
                f"line them {d} vertically",
                f"place the first item {e}, finish at the {b}",
                f"one above the other, {v}",
                f"draw a straight vertical line {d}ward",
                f"stack them in {v} sequence",
            ]
        elif cls < 6:
            a, b, d, v, e, c, k = (
                ("top", "bottom", "down", "descending", "high", "upper", "lower")
                if cls == 4
                else ("bottom", "top", "up", "ascending", "low", "lower", "upper")
            )
            examples = [
                f"go {a} left to {b} right",
                f"start {a} left, end {b} right",
                f"work {d} the page at an angle toward the right",
                f"{c} left to {k} right along a line",
                f"{a} left, center, {b} right",
                f"run diagonally toward the {b} right",
                f"start at the {a} left edge and move {d} to the right",
                f"first on the {a} left, next in the middle, last on the {b} right",
                f"go {d} and to the right at a slant",
                f"one {v} diagonal with the first on the left",
                f"line them {d} diagonally from left to right",
                f"place the first item {e} at left, finish at the {b} right",
                f"a {v} line across the page",
                f"draw a sloping line {d}ward to the right",
                f"slope {d}ward starting from the left side",
            ]
        else:
            a, b, d, e, c, k = (
                ("top", "bottom", "up", "high", "upper", "lower")
                if cls == 6
                else ("bottom", "top", "down", "low", "lower", "upper")
            )
            tri = "upright" if cls == 6 else "inverted"
            examples = [
                f"a triangle with one at {a}, two at {b}",
                f"start {a}, end with two at {b}",
                f"point {d} in a triangle",
                f"{a} in the middle, {b} left, {b} right",
                f"{a}, {b} left and {b} right",
                f"one centered {e} with a pair at the {b}",
                f"start at the {a} edge and complete an {tri} triangle",
                f"first on the {a}, next on the {b} left, last on the {b} right",
                f"pyramid with its point at the {a}",
                f"one at the {a}, two on the {k} row",
                f"{tri} three point formation",
                f"place the first item {e}, and the others at the {b}",
                f"triangle pointing {d} with the first at the tip",
                f"draw a triangle starting at the {c} point",
                f"{tri} triangular layout from apex to corners",
            ]
        for s in examples:
            for p in [
                "",
                "Please ",
                "Three objects. ",
                "In order, ",
                "My request is to ",
                "Keep this order and ",
            ]:
                text = p + s + "."
                train.append(dict(text=text[0].upper() + text[1:], group=cls))
    rows = [r["text"].lower().strip() for data in sets for r in data]
    need(len(set(rows)) == len(rows), "duplicate prompt")
    write(dest / "phrases.json", sets)
    with (dest / "train.npz").open("xb") as f:
        np.savez(f, group=[a["group"] for a in train])
    for k in ["dev.npz", "new.npz"]:
        clone(old / k, dest / k)
    write(dest / "split.json", {k.name: sha(k) for k in dest.iterdir()})


if __name__ == "__main__":
    broaden(Path(sys.argv[1]))
