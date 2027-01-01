"""A separate image-space evaluator. This module is never imported by the model."""

from base195 import *
import numpy as np
from scipy.ndimage import label, find_objects, binary_closing
from PIL import Image
from scene194 import SHAPE, COLOR
import colorsys


def signature(m):
    yy, xx = np.nonzero(m)
    a = m[yy.min() : yy.max() + 1, xx.min() : xx.max() + 1]
    h, w = a.shape
    thumb = (
        np.array(
            Image.fromarray(a.astype("uint8") * 255).resize(
                (40, 40), Image.Resampling.BILINEAR
            )
        )
        / 255.0
    )
    return np.r_[thumb.ravel(), np.log(w / h) * 13]


def proposals(rgb):
    pix = rgb.astype(float) / 255.0
    mask = pix.max(2) > 0.49
    ids, n = label(binary_closing(mask, iterations=1), structure=np.ones((3, 3)))
    results = []
    for j, sl in enumerate(find_objects(ids), 1):
        current = ids[sl] == j
        if current.sum() < 120:
            continue
        s = pix[sl][current]
        hue = [
            colorsys.rgb_to_hsv(*c)[0]
            for c in s[:: max(1, len(s) // 128)]
            if np.ptp(c) > 0.2
        ]
        if not hue:
            continue
        H = np.mean(np.exp(np.array(hue) * 6.283185307j))
        left = sl[1].start
        right = sl[1].stop
        top = sl[0].start
        bottom = sl[0].stop
        center = [(left + right) / 2, (top + bottom) / 2]
        edge = min(left, top, rgb.shape[1] - right, rgb.shape[0] - bottom) <= 2
        results.append(
            dict(
                x=center[0],
                y=center[1],
                hue=H,
                signature=signature(current),
                edge=bool(edge),
                area=int(current.sum()),
            )
        )
    return results


class Judge:
    def __init__(self):
        from teach193 import teacher

        self.shapes = {}
        self.colors = {k: [] for k in COLOR}
        for i, k in enumerate(SHAPE):
            refs = []
            for j, img in enumerate(teacher(k)):
                if (j - 3 * i - 1) % 4 == 0:
                    continue
                obs = max(
                    proposals((img.permute(1, 2, 0).numpy() * 255).astype("uint8")),
                    key=lambda i: i["area"],
                )
                refs.append(obs["signature"])
                self.colors[COLOR[j]].append(obs["hue"])
            self.shapes[k] = np.mean(refs, 0)
        self.colors = {k: np.mean(v) for k, v in self.colors.items()}

    def __call__(self, rgb):
        out = []
        for p in proposals(rgb):
            s, h = p.pop("signature"), p.pop("hue")
            p["shape"] = min(
                self.shapes, key=lambda k: np.linalg.norm(s - self.shapes[k])
            )
            p["color"] = min(self.colors, key=lambda k: abs(h - self.colors[k]))
            out.append(p)
        return out


def rel(a, b, rule):
    dx, dy = b["x"] - a["x"], b["y"] - a["y"]
    return {"X": abs(dx) <= 46, "Y": abs(dy) <= 40, "U": dy > 45, "L": dx > 45}[rule]


def evaluate(proposals, objects, predicates):
    paired = [
        next(
            (
                r
                for r in proposals
                if r["color"] == obj["color"]
                and r["shape"] == obj["shape"]
                and not r["edge"]
            ),
            None,
        )
        for obj in objects
    ]
    total = len(paired) + len(predicates)
    matches = sum(v is not None for v in paired)
    good = []
    for a, s, b in predicates:
        p, q = paired[int(a)], paired[int(b)]
        good.append(bool(p is not None and q is not None and rel(p, q, s)))
    return dict(
        matched=matches,
        conditions=good,
        fraction=(matches + sum(good)) / total,
        perfect=matches == len(paired) and all(good) and len(proposals) == len(paired),
        observed=proposals,
    )


def score(folder):
    rules = read(WORK / "judge.json")
    protocol = read(folder / "protocol.json")
    need(sha(WORK / "judge.json") == protocol["judge"], "judge changed")
    judge = Judge()
    table = []
    for ind, row in enumerate(read(folder / "runs.json")):
        k = row["case"]
        d = protocol["briefs"][k]
        record = dict(case=k, repeat=row["rep"])
        for mode in protocol["conditions"]:
            p = row.get(mode, {})
            if not p.get("valid"):
                record[mode] = dict(valid=False, perfect=False, fraction=0.0)
                continue
            f = (
                folder
                / f"r{row['rep']}-{((ind % len(rules)) // 4) * 4:02}"
                / (k + "-" + mode + ".png")
            )
            need(sha(f) == p["png"], "image mismatch")
            measurement = evaluate(
                judge(np.array(Image.open(f))), d["objects"], rules[k]
            )
            record[mode] = dict(valid=True, **measurement)
        table.append(record)
    stats = {}
    for m in protocol["conditions"]:
        stats[m] = dict(
            valid=sum(r[m]["valid"] for r in table),
            perfect=sum(r[m]["perfect"] for r in table),
            mean=float(np.mean([r[m]["fraction"] for r in table])),
            improved=sum(r[m]["fraction"] > r["draft"]["fraction"] for r in table),
            worse=sum(r[m]["fraction"] < r["draft"]["fraction"] for r in table),
        )
    write(folder / "independent.json", dict(stats=stats, table=table))
    log(stats)


if __name__ == "__main__":
    score(Path(sys.argv[1]))
