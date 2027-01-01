from repair198 import *
from time198 import *
from safetensors.torch import load_file, save_file


def blind():
    return [
        [
            "What was the original front shade before the rotation?",
            "What hue meets your eyes in the image as given?",
            "If we leave the scene alone, which color is in front?",
            "Looking straight at it now, what color can you see?",
            "Which color would face forward if the action were cancelled?",
            "Name the color presently facing me.",
        ],
        [
            "Which color will I face when that move is over?",
            "After you obey the instruction, name the front face color.",
            "What hue comes to the front following the rotation?",
            "What color should face the observer when we finish?",
            "Which side color ends up in view after we rotate?",
            "What will be the new forward shade?",
        ],
        [
            "Classify the recording as music, sound or speech.",
            "What is the category of the recording?",
            "Which type of clip was played?",
        ],
        [
            "Tell me which command you heard.",
            "Which word did the speaker use?",
            "What instruction was spoken aloud?",
        ],
    ]


def unrelated():
    return [
        "Please repeat my words.",
        "Repeat the sound you heard.",
        "Say the last command.",
        "Can you identify this spoken instruction?",
        "What did I just tell you to do?",
        "Name the instruction in this recording.",
        "What is the audio type?",
        "How would you describe this sound?",
        "Give the name of this sound class.",
        "Tell me what you hear.",
        "What can you hear in this clip?",
        "Can you repeat the word?",
        "What is two plus three?",
        "What color is visible at the moment?",
        "Which face is currently nearest to the viewer?",
        "Which side is at the front to start with?",
        "What do you see initially?",
        "What happens if the cube does not turn?",
        "Which color is the first one you see?",
        "What color is visible without moving it?",
        "Which hue appears before I give the command?",
        "What color faces you at the start?",
        "What is the front color while it stays still?",
        "What color is shown on the unrotated object?",
    ]


def ridge(x, y, lamb):
    x = x.double()
    return (
        torch.linalg.solve(
            x @ x.T + lamb * torch.eye(len(x), device=x.device, dtype=x.dtype),
            y.double(),
        ).T
        @ x
    ).float()


def classify(clock, q, y):
    pred = clock.timeline(q).argmax(1)
    return dict(
        pred=pred.tolist(), truth=y.tolist(), correct=int((pred == y).sum()), n=len(y)
    )


@torch.no_grad()
def fit(m, out):
    out.mkdir()
    root = FLOW / "hinge"
    lock = read(root / "lock.json")
    need(
        lock["parent"] == m.digest and sha(root / "edit.safetensors") == lock["digest"],
        "lineage",
    )
    trained = read(root / "time.json")
    n = trained["n"]
    x = load_file(root / "time.safetensors", device="cuda")["features"]
    y = torch.tensor([v[1] for v in trained["questions"]], device="cuda")
    clock = Chronology().cuda()
    clock.change.copy_(load_file(root / "edit.safetensors", device="cuda")["delta"])
    clock.center.copy_(x[:n].mean(0))
    clock.order.weight.copy_(ridge(x[:n] - clock.center, F.one_hot(y[:n], 3), 0.02))
    event = classify(clock, x[n:], y[n:])
    log("time", event)
    data = prior()
    known = read(root / "outputs.json")
    labels = {}
    for r, z in zip(data, known, strict=True):
        need(r["prompt"] == z["prompt"], "row order")
        q = r["prompt"]
        wins = any(
            a != g == b for g, a, b in zip(r["truth"], r["original"], z["words"])
        )
        labels[q] = max(labels.get(q, 0), int(wins))
    # Learn a conservative edit direction from the earlier panels and additional temporal examples.
    for s in unrelated():
        labels.setdefault(s, 0)
    probes = reserved() + blind()
    need(not set(labels) & set(sum(probes, [])), "wording leak")
    cache = {}

    def get(q):
        if q not in cache:
            cache[q] = question(m, q)
        return cache[q]

    trainq = torch.cat([pooled(get(q)[0]) for q in labels])
    mat = torch.cat([trainq, x[:n]]) - clock.center
    wanted = torch.cat(
        [torch.tensor(list(labels.values()), device="cuda"), (y[:n] == 2).float()]
    )[:, None]
    w = ridge(mat, wanted, 0.015)
    # Satisfy anchor responses exactly after ridge fitting the broader task cues.
    rows = mat[: len(labels)]
    w += ridge(rows, wanted[: len(rows)] - rows @ w.T, 1.0e-7)
    clock.select.weight.copy_(w)
    need(
        (clock.score(trainq).view(-1) == wanted[: len(labels), 0]).all(), "anchor drift"
    )
    save_file(clock.cpu().state_dict(), out / "weights.safetensors")
    clock.cuda()
    write(
        out / "lock.json",
        dict(
            weights=sha(out / "weights.safetensors"),
            source=lock["digest"],
            parent=m.digest,
            training=labels,
            n=n,
            temporality=event,
            probe=probes,
        ),
    )
    log("locked", len(labels))
    xs, ys = panel(m, "independent")
    x2 = visual_cases(m)
    cases = {
        "independent": xs,
        "wording": xs,
        "replay": xs,
        "new_poses": [x2] * 4,
        "replay_poses": [x2] * 4,
    }
    for key in ["new", "prior"]:
        cases[key] = panel(m, key)[0]

    def trial(q, x):
        h = get(q)
        score = float(clock.score(pooled(h[0])))
        logits = [
            reply(m, Routed(m, clock), h, part).argmax(-1) for part in x.split(16)
        ]
        return score, [
            m.tokenizer.decode([j]).strip() for j in torch.cat(logits).tolist()
        ]

    records = []
    for i, r in enumerate(data):
        s, w = trial(r["prompt"], cases[r["panel"]][r["task"]])
        records.append(
            dict(prompt=r["prompt"], panel=r["panel"], task=r["task"], score=s, words=w)
        )
        if i % 40 == 0:
            log("replayed", i)
    write(out / "outputs.json", records)
    for setname, groups in [("fresh", reserved()), ("blind", blind())]:
        fresh = []
        for task, group in enumerate(groups):
            for q in group:
                s, w = trial(q, xs[task])
                base = decode(m, get(q), xs[task])
                fresh.append(
                    dict(
                        prompt=q,
                        task=task,
                        score=s,
                        original=base,
                        edited=w,
                        truth=ys[task],
                    )
                )
        write(out / (setname + ".json"), fresh)
        log(
            setname,
            [
                (
                    z["task"],
                    round(z["score"], 2),
                    sum(
                        a != g == b
                        for a, b, g in zip(z["original"], z["edited"], z["truth"])
                    ),
                    sum(
                        a == g != b
                        for a, b, g in zip(z["original"], z["edited"], z["truth"])
                    ),
                )
                for z in fresh
                if z["score"]
            ],
        )


if __name__ == "__main__":
    fit(load_world(), Path(sys.argv[1]))
