"""Use only training colors and outlines to inspect the spatial layout of new icon combinations."""

from base194 import *
from scene194 import Canvas, SHAPE, COLOR, save_image
from teach193 import teacher, outline, color_vector
import torch, numpy as np
from PIL import Image
from torch.nn import functional as F


def checks(out):
    out.mkdir()
    frames = torch.cat([teacher(x) for x in SHAPE])
    i, j = torch.cartesian_prod(torch.arange(12), torch.arange(8)).T
    sel = (j - i * 3 - 1) % 4 != 0
    hue = torch.stack([color_vector(frames[sel & (j == k)]).mean(0) for k in range(8)])
    mask = torch.stack([outline(frames[sel & (i == k)]).mean(0) for k in range(12)])
    c = Canvas.cached("cpu")
    rng = np.random.default_rng(194)
    tests = []
    for rep in range(4):
        cells = rng.permutation(12)
        items = []
        for k, s in enumerate(cells):
            col = (s * 3 + 1 + 4 * (rep % 2)) % 8
            item = dict(
                shape=SHAPE[s],
                color=COLOR[col],
                size=int(rng.choice([104, 119, 133, 144])),
                at=[
                    int(88 + 176 * (k % 4) + rng.integers(-9, 10)),
                    int(88 + 176 * (k // 4) + rng.integers(-9, 10)),
                ],
            )
            items.append(item)
        plan = dict(canvas=[704, 528], items=items)
        write(out / ("board" + str(rep) + ".json"), plan)
        render = c.image(plan)
        save_image(render, out / ("board" + str(rep) + ".png"))
        for k, it in enumerate(items):
            cx, cy = it["at"]
            width = it["size"]
            cell = render[
                :,
                176 * (k // 4) : 176 * (k // 4 + 1),
                176 * (k % 4) : 176 * (k % 4 + 1),
            ]
            pos = torch.nonzero(cell.amax(0) > 0.49)
            need(len(pos) > 0, "empty cell")
            y, x = ((pos.amax(0) + pos.amin(0)) / 2).tolist()
            x += 176 * (k % 4)
            y += 176 * (k // 4)
            left = cx - width // 2
            top = cy - width // 2
            crop = F.interpolate(
                render[None, :, top : top + width, left : left + width],
                size=128,
                mode="bilinear",
            )
            a = SHAPE[int(torch.cdist(outline(crop), mask).argmin())]
            b = COLOR[int(torch.cdist(color_vector(crop), hue).argmin())]
            tests.append(
                dict(
                    **it,
                    observed_shape=a,
                    observed_color=b,
                    bounds_center=[x, y],
                    distance=float(np.hypot(x - cx, y - cy)),
                )
            )
    stats = dict(
        both=sum(
            t["shape"] == t["observed_shape"] and t["color"] == t["observed_color"]
            for t in tests
        ),
        colors=sum(t["color"] == t["observed_color"] for t in tests),
        shapes=sum(t["shape"] == t["observed_shape"] for t in tests),
        median_px=float(np.median([t["distance"] for t in tests])),
        within16=sum(t["distance"] <= 16 for t in tests),
    )
    log(stats)
    write(out / "checks.json", dict(metrics=stats, rows=tests))


if __name__ == "__main__":
    checks(Path(sys.argv[1]))
