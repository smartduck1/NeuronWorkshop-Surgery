from stress198 import *
from links196 import layer196
from types import SimpleNamespace


class Standin:
    predict = DorySense.predict
    visual_atlas = DorySense.visual_atlas


def assemble():
    block = SimpleNamespace(mlp=layer196())
    for k, name, cls in [
        ("hearing", "hearing", Hearing),
        ("turn", "dynamics", Turn),
        ("material", "materials", Material),
        ("retinal", "retinal", Retinal),
    ]:
        n = cls()
        n.load_state_dict(load_file(SITE / name / "weights.safetensors"))
        setattr(block, k, n.eval().cuda())
    m = Standin()
    m.model = SimpleNamespace(layers={19: block})
    return m


@torch.no_grad()
def collection(m, fold_id, seed, start=0):
    pool, y, fold, refs, _ = inputs()
    torch.manual_seed(seed)
    ix = torch.cat(
        [
            torch.where((fold == fold_id) & (y == k))[0][start : start + 32]
            for k in range(4)
        ]
    )
    p = frame(torch.randn(len(ix), 6, device="cuda"))
    labels = y[ix]
    correct = teacher(target(labels)) @ p
    rgb = paint(p, m.visual_atlas(), torch.randint(3, (len(ix),), device="cuda"))
    x = torch.cat(
        [
            m.predict(rgb[j : j + 16], pool[ix[j : j + 16]])[-1]
            for j in range(0, len(ix), 16)
        ]
    )
    return x, colors(p), colors(correct)


@torch.no_grad()
def run(out):
    m = assemble()
    x, p, f = collection(m, 1, 39812)
    raw = read(FLOW / "separate/panel-results.json")["rows"]
    need(
        raw[0]["truth"] == p and next(r["truth"] for r in raw if r["task"] == 1) == f,
        "misaligned",
    )
    prev, _ = panel(m, "new")
    past, _ = panel(m, "prior")
    bases, _ = panel(m, "independent")
    more = visual_cases(m)
    save_file(
        {
            "separate": x.cpu(),
            "new": prev[0].cpu(),
            "prior": past[0].cpu(),
            "independent": bases[0].cpu(),
            "new_poses": more.cpu(),
        },
        out,
    )
    readout = load_file(FLOW / "signed/weights.safetensors", device="cuda")["readout"]
    for j in [109, 24]:
        z = (readout @ x[j, 9:18] / 4).tolist()
        log(j, p[j], f[j], NAMES[np.argmax(z)], z)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
