"""Learn from scattered arrangements independently of the held-out language and rendering tests."""

from fit195 import *
from studio194 import *
from thought195 import *

QUESTIONS = [
    [
        "Which edge is closer, left or right?",
        "Less space on the left or right?",
        "Which side is nearer? Left or right?",
        "Where is the smaller horizontal margin?",
        "Nearest horizontal boundary, left or right?",
        "Choose the closest side, left or right.",
    ],
    [
        "Which edge is closer, top or bottom?",
        "Less space on the top or bottom?",
        "Which side is nearer? Top or bottom?",
        "Where is the smaller vertical margin?",
        "Nearest vertical boundary, top or bottom?",
        "Choose the closest side, top or bottom.",
    ],
]


def train(folder, out, steps):
    out.mkdir()
    need(
        sha(folder / "inner.safetensors") == read(folder / "locked.json")["weights"],
        "bad inner branch",
    )
    torch.manual_seed(175885)
    m = load_studio(PARENT).eval().requires_grad_(False)
    inner = get_network(load_file(folder / "inner.safetensors", device="cuda"))
    m.model.layers[19].imagination = inner
    art, reps, bg = artifacts()
    bridge = Thought().cuda()
    optimizer = torch.optim.AdamW(bridge.parameters(), lr=0.0025)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, steps, eta_min=0.00016
    )
    prompts = [[question(m, t) for t in group] for group in QUESTIONS]
    targets = tokens(m, ["left", "right", "top", "bottom"]).view(2, 2)
    proto = dict(
        model=m.digest,
        fit=sha(folder / "inner.safetensors"),
        seed=175885,
        questions=QUESTIONS,
        source=sha(__file__),
        steps=steps,
        decision="fixed final step, no test tuning",
        bridge=sha(WORK / "thought195.py"),
    )
    write(out / "protocol.json", proto)
    log("ready", targets)
    start = tick()
    trace = []
    for i in range(steps):
        n = 16
        which = i % 2
        with torch.no_grad():
            shape = torch.randint(12, (n, 3), device="cuda")
            color = (
                shape * 3
                + torch.tensor([0, 2, 3, 4, 6, 7], device="cuda")[
                    torch.randint(6, (n, 3), device="cuda")
                ]
            ) % 8
            glyph = make_content(art, reps, shape, color)
            size = torch.rand((n, 3), device="cuda") * 0.5 + 0.65
            if i % 4 < 2:
                pos = torch.rand(n, 3, 2, device="cuda") * 1.24 - 0.62
            else:
                pos = teacher(torch.randint(8, (n,), device="cuda"), size)
            pos = (pos + (torch.rand(n, 1, 2, device="cuda") - 0.5) * 0.45).clamp(
                -0.85, 0.85
            )
            # The supervision estimates the nearest margin using the centers and approximate extents.
            lo = (pos[:, :, which] - size * ([0.18, 0.24][which])).amin(1)
            hi = (pos[:, :, which] + size * ([0.18, 0.24][which])).amax(1)
            target = targets[which][((lo + hi) > 0).long()]
            field = inner.paint(glyph, pos, size)
            query = prompts[which][int(torch.randint(6, (1,)))]
        optimizer.zero_grad(set_to_none=True)
        logits = answer(m, query, field, bridge)
        loss = F.cross_entropy(logits, target)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            bridge.parameters(), 1.0, error_if_nonfinite=True
        )
        optimizer.step()
        schedule.step()
        if i % 60 == 0 or i + 1 == steps:
            row = dict(
                step=i + 1,
                loss=float(loss.detach()),
                hits=int((logits.argmax(1) == target).sum()),
                elapsed=tick() - start,
            )
            trace.append(row)
            log(row)
    weights = load_file(folder / "inner.safetensors")
    weights.update(
        {"thought." + k: v.detach().cpu() for k, v in bridge.state_dict().items()}
    )
    save_file(weights, out / "inner.safetensors")
    write(
        out / "locked.json",
        dict(
            weights=sha(out / "inner.safetensors"),
            chosen=steps,
            trace=trace,
            protocol=sha(out / "protocol.json"),
        ),
    )


if __name__ == "__main__":
    train(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
