"""Post-hoc sensitivity analysis across every scene. Join small close fragments of similar hue. A separate image-space evaluator. This module is never imported by the model."""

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
    masks = []
    for j, sl in enumerate(find_objects(ids), 1):
        current = ids[sl] == j
        if current.sum() < 26:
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
        masks.append((sl, current))
    # No class, predicted pose or reference object count influences segmentation.
    boxes = []
    used = set()
    for i in sorted(range(len(results)), key=lambda j: -results[j]["area"]):
        obj = results[i]
        if i in used or obj["area"] < 120:
            continue
        big = masks[i][0]
        span = max(a.stop - a.start for a in big)
        linked = [i]
        for k, other in enumerate(results):
            if (
                k in used
                or other["area"] > obj["area"] * 0.21
                or abs(other["hue"] - obj["hue"]) > 0.38
            ):
                continue
            small = masks[k][0]
            gap = (
                sum(
                    max(b.start - a.stop, a.start - b.stop, 0) ** 2
                    for a, b in zip(big, small)
                )
                ** 0.5
            )
            if gap <= 0.13 * span:
                linked.append(k)
                used.add(k)
        if len(linked) == 1:
            boxes.append(obj)
            continue
        m = np.zeros_like(mask)
        for k in linked:
            sl, mask_k = masks[k]
            m[sl] |= mask_k
        yy, xx = np.nonzero(m)
        boxes.append(
            dict(
                x=float((xx.min() + xx.max() + 1) * 0.5),
                y=float((yy.min() + yy.max() + 1) * 0.5),
                hue=obj["hue"],
                signature=signature(m),
                edge=bool(obj["edge"] or any(results[k]["edge"] for k in linked)),
                area=int(m.sum()),
            )
        )
    return boxes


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


if __name__ == "__main__":
    import measure195

    measure195.Judge = Judge
    folder, out = map(Path, sys.argv[1:])
    out.mkdir()
    measure195.placements(folder, out)
    write(
        out / "manifest.json",
        dict(
            role="post hoc detector sensitivity, secondary only",
            source=sha(__file__),
            evaluation=sha(measure195.__file__),
            inputs=sha(folder / "complete.json"),
            pixels=sha(out / "pixels.json"),
        ),
    )
