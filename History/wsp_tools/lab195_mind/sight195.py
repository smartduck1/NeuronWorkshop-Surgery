"""Learn a pixel reader and shape checks from the training pairs of the parent generator."""

from base195 import *
from scene194 import Canvas, COLOR, SHAPE
from paint193 import (
    pixels,
    render,
    load_file,
    save_file,
    load_decoder,
    latents,
    torch,
    np,
)
from torch import nn
from torch.nn import functional as F
from vision193 import weights, tower
from safetensors import safe_open


def init_obs():
    return nn.Sequential(
        nn.Linear(3, 48), nn.SiLU(), nn.Linear(48, 48), nn.SiLU(), nn.Linear(48, 9)
    )


def segment(x, reader):
    return reader(x.permute(1, 2, 0)).softmax(-1)


def zones(probs):
    # Each connected silhouette gets one color vote. Shading can change the winning pixel class within an object.
    from scipy.ndimage import label, find_objects

    p = probs.detach().cpu().numpy()
    group, n = label(p[:, :, 8] < 0.5, structure=np.ones((3, 3)))
    found = {}
    for j, box in enumerate(find_objects(group), 1):
        sel = group[box] == j
        area = int(sel.sum())
        if area < 60:
            continue
        votes = p[box][sel, :8].sum(0)
        name = COLOR[int(votes.argmax())]
        if name in found and area <= found[name]["area"]:
            continue
        y, x = np.nonzero(sel)
        yy = box[0].start
        xx = box[1].start
        found[name] = dict(
            x=int(round(x.mean())) + xx,
            y=int(round(y.mean())) + yy,
            box=[xx, yy, box[1].stop - 1, box[0].stop - 1],
            area=area,
            confidence=float(votes.max() / area),
        )
    return found


def shape_feats(frames, vision):
    features = []
    for x in frames.split(16):
        f = tower((255 * x).round().byte().permute(0, 2, 3, 1), vision)
        features.append(
            torch.cat([F.normalize(f[k]) for k in ["p17", "p21", "v23"]], 1)
        )
    return torch.cat(features)


class Reader:
    def __init__(self, state, vision):
        self.w = state
        self.vision = vision
        self.net = init_obs().to(state["A"].device)
        self.net.load_state_dict(
            {k[4:]: v for k, v in state.items() if k.startswith("net.")}
        )
        self.net.eval().requires_grad_(False)

    def shapes(self, b):
        return (
            (F.normalize(shape_feats(b, self.vision) - self.w["mean"]) @ self.w["A"])
            .argmax(-1)
            .tolist()
        )

    @torch.no_grad()
    def observe(self, x):
        # This method receives just decoded RGB and has no access to model requests or plans.
        p = segment(x, self.net)
        found = zones(p)
        crops = []
        for name, o in found.items():
            x1, y1, x2, y2 = o["box"]
            size = max(x2 - x1, y2 - y1) + 1
            u, v = (x2 + x1) / 2, (y2 + y1) / 2
            t = torch.linspace(-0.70, 0.70, 128, device=x.device) * size
            Y, X = torch.meshgrid(t + v, t + u, indexing="ij")
            grid = torch.stack(
                [2 * X / (x.shape[-1] - 1) - 1, 2 * Y / (x.shape[-2] - 1) - 1], -1
            )
            src = torch.where(
                (p[:, :, COLOR.index(name)] > 0.30)[None],
                x,
                x.new_tensor([0.08, 0.1, 0.18])[:, None, None],
            )
            crop = F.grid_sample(
                src[None], grid[None], align_corners=True, padding_mode="border"
            )
            crops.append(crop)
        if crops:
            for info, i in zip(found.values(), self.shapes(torch.cat(crops))):
                info["shape"] = SHAPE[i]
        return found


def train(out):
    out.mkdir()
    torch.manual_seed(195)
    c = Canvas.cached("cuda")
    a = read(PRE / "paint/evidence.json")
    train = torch.tensor(a["training"])
    test = torch.tensor(a["reserved"])
    need(len(train) == 72 and len(test) == 24, "pair split")

    def make(ids):
        return render(c.art, c.s["shape"][ids[:, 0]], c.s["color"][ids[:, 1]], c.net)

    x = make(train)
    model = init_obs().cuda()
    y = train[:, 1].cuda()[:, None, None].expand(-1, 128, 128)
    labels = torch.where(x.max(1).values > 0.45, y, 8).flatten()
    values = x.permute(0, 2, 3, 1).reshape(-1, 3)
    opt = torch.optim.AdamW(model.parameters(), lr=0.012)
    for i in range(700):
        ix = torch.randint(len(values), (4096,), device="cuda")
        z = model(values[ix])
        loss = F.cross_entropy(z, labels[ix])
        opt.zero_grad()
        loss.backward()
        opt.step()
    with safe_open(PARENT / "model.safetensors", framework="pt") as src:
        v = {
            k[7:]: src.get_tensor(k).cuda()
            for k in src.keys()
            if k.startswith("vision.")
        }
    f = shape_feats(x, v)
    mu = f.mean(0)
    f = F.normalize(f - mu)
    eye = torch.eye(len(f), device="cuda") * 0.015
    B = f.T @ torch.linalg.solve(
        f @ f.T + eye, F.one_hot(train[:, 0].cuda(), 12).float()
    )
    w = {"A": B, "mean": mu, **{"net." + k: v for k, v in model.state_dict().items()}}
    save_file(
        w,
        out / "reader.safetensors",
        metadata={"parent": read(PARENT / "experiment.json")["model"]},
    )
    r = Reader(w, v)
    results = []
    for frame, (s, j) in zip(make(test), test):
        z = r.observe(frame)
        results.append(
            dict(
                expected=[COLOR[j], SHAPE[s]],
                observed=z,
                localized=COLOR[j] in z,
                correct=z.get(COLOR[j], {}).get("shape") == SHAPE[s],
            )
        )
    log(
        "held out glyphs",
        sum(i["localized"] for i in results),
        sum(i["correct"] for i in results),
    )
    write(
        out / "results.json",
        dict(
            reader=sha(out / "reader.safetensors"), train=train.tolist(), test=results
        ),
    )


if __name__ == "__main__":
    train(Path(sys.argv[1]))
