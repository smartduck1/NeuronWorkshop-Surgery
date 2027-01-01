from cortex196 import *
from fit_eye196 import ready, random_pose
from fit_ears196 import inputs


def leading(pose):
    z = pose[:, 2, :]
    k = z.abs().argmax(-1)
    return 2 * k + (z.gather(1, k[:, None]).squeeze(1) < 0).long()


def fit(folder, steps):
    folder.mkdir()
    seed = 713196
    torch.manual_seed(seed)
    m = load_mind(MIND)
    log("host", m.digest)
    block = m.model.layers[19]
    hearing = ready(Hearing, "hearing")
    feat, label, fold, *_ = inputs()
    with torch.no_grad():
        feats = [hearing(block.mlp, x)[0] for x in feat.split(192)]
        acoustic_logits = torch.cat(feats)
        need(torch.isfinite(acoustic_logits).all(), "invalid hearing")
    bridge = Exchange().cuda()
    opt = torch.optim.AdamW(bridge.parameters(), lr=0.0024)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.0001)
    questions = [
        [
            ASK[0],
            "Before moving, what color faces the camera?",
            "Identify the color in front before rotation.",
        ],
        [
            ASK[1],
            "Which color will be in front after moving?",
            "Identify the color in front after rotation.",
        ],
        [ASK[2], "Speech, music or sound?", "Name the kind of audio."],
        [ASK[3], "Which word was spoken?", "Name the spoken command."],
    ]
    hidden = [[question(m, q) for q in prompts] for prompts in questions]
    targets = [
        tokens(m, names)
        for names in [NAMES, NAMES, ["speech", "sound", "music"], WORDS]
    ]
    idx = [torch.where((fold == 0) & (label == j))[0] for j in range(28)]
    rng = np.random.default_rng(seed)
    lookup = [v.cpu().numpy() for v in idx]
    write(
        folder / "protocol.json",
        dict(
            parent=m.digest,
            hearing=sha(SITE / "hearing/weights.safetensors"),
            seed=seed,
            questions=questions,
            steps=steps,
            rule="fixed final step",
        ),
    )
    hist = []
    start = tick()
    for i in range(steps):
        mode = [0, 1, 2, 3, 0, 1][i % 6]
        n = 20
        with torch.no_grad():
            # Independent current and future orientations keep the payload channels identifiable.
            p = random_pose(n)
            q = random_pose(n)
            classes = rng.integers(8 if mode == 3 else 28, size=n)
            ix = torch.tensor(
                [v[rng.integers(len(v))] for v in (lookup[j] for j in classes)],
                device="cuda",
            )
            y = label[ix]
            audio = acoustic_logits[ix]
            gold = [leading(p), leading(q), (y >= 8).long() + (y >= 18).long(), y][mode]
            payload = compose(p, q, audio)
            query = hidden[mode][rng.integers(3)]
            expected = targets[mode][gold]
        opt.zero_grad(set_to_none=True)
        logits = reply(m, bridge, query, payload)
        loss = F.cross_entropy(logits, expected)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            bridge.parameters(), 1.0, error_if_nonfinite=True
        )
        opt.step()
        decay.step()
        if (i + 1) % 121 == 0 or i == steps - 1:
            hist.append(
                dict(
                    step=i + 1,
                    task=mode,
                    correct=int((logits.argmax(1) == expected).sum()),
                    seconds=tick() - start,
                )
            )
            log(hist[-1])
    save_file(bridge.cpu().state_dict(), folder / "weights.safetensors")
    write(
        folder / "lock.json",
        dict(
            trace=hist, weights=sha(folder / "weights.safetensors"), code=sha(__file__)
        ),
    )


if __name__ == "__main__":
    fit(Path(sys.argv[1]), int(sys.argv[2]))
