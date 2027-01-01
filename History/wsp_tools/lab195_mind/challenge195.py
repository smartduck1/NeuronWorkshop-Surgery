"""New paired interventions that keep the mean of object coordinates constant. Answers before decoding."""

from test195 import *


@torch.no_grad()
def challenge(m, out):
    out.mkdir()
    seed = 781411
    rng = np.random.default_rng(seed)
    N = 96
    write(
        out / "rules.json",
        dict(
            seed=seed,
            per=N,
            model=m.digest,
            code=sha(__file__),
            metrics="signed nearer margin. Also report genuine flips, near ties and off-axis invariance",
        ),
    )
    art, reps = m.imagery()
    net = m.model.layers[19].imagination
    pairs = []
    info = []
    for axis in range(2):
        for variation in ["balanced", "size", "nuisance"]:
            shapes = np.array([rng.choice(12, 3, replace=False) for _ in range(N)])
            colors = (3 * shapes + 1 + 4 * rng.integers(2, size=shapes.shape)) % 8
            glyph = make_content(
                art,
                reps,
                torch.tensor(shapes, device="cuda"),
                torch.tensor(colors, device="cuda"),
            )
            pos = np.zeros((N, 3, 2))
            pos[:, :, axis] = rng.uniform(0.52, 0.59, (N, 1)) * np.array(
                [-1.0, 0.0, 1.0]
            )
            pos[:, :, 1 - axis] = rng.choice([-1.0, 1.0], size=(N, 1)) * np.array(
                [-0.31, 0.41, -0.10]
            )
            pos[:, :, 1 - axis] += rng.uniform(-0.09, 0.09, (N, 1))
            size = rng.uniform(0.76, 1.10, (N, 3))
            amt = rng.uniform(0.04, 0.116, (N, 1))
            size[:, 0] = size[:, 2]
            mid = size[:, 1].copy()
            if variation == "nuisance":
                pos[:, :, axis] += rng.uniform(-0.13, 0.13, (N, 1))
            positions = []
            sizes = []
            for sign in [-1, 1]:
                q = pos.copy()
                s = size.copy()
                if variation == "size":
                    s[:, 0] = 0.92 + 0.24 * sign
                    s[:, 2] = 0.92 - 0.24 * sign
                else:
                    target = axis if variation == "balanced" else 1 - axis
                    q[:, :, target] += sign * amt * np.array([1.0, -2.0, 1.0])
                positions.append(q)
                sizes.append(s)
                field = net.paint(
                    glyph,
                    torch.tensor(q, device="cuda", dtype=torch.float),
                    torch.tensor(s, device="cuda", dtype=torch.float),
                )
                pairs.append(field)
            need(
                np.allclose(positions[0].mean(1), positions[1].mean(1))
                and np.allclose(sizes[0].sum(1), sizes[1].sum(1)),
                "invalid control",
            )
            info.append(
                dict(
                    axis=axis,
                    condition=variation,
                    positions=np.asarray(positions).tolist(),
                    sizes=np.asarray(sizes).tolist(),
                    shapes=shapes.tolist(),
                    colors=colors.tolist(),
                )
            )
    answers = []
    for j, a in enumerate(info):
        fields = torch.cat(pairs[2 * j : 2 * j + 2])
        ans = [read_words(m, question(m, q), fields) for q in QUESTIONS[a["axis"]]]
        answers.append(dict(**a, answers=ans))
    write(out / "before_pixels.json", answers)
    log("sealed language results")
    decode(load_decoder(art), torch.cat(pairs), out, "probe")
    write(
        out / "complete.json",
        dict(answers=sha(out / "before_pixels.json"), rules=sha(out / "rules.json")),
    )


if __name__ == "__main__":
    challenge(load_mind(WORK / "DoryMind"), Path(sys.argv[1]))
