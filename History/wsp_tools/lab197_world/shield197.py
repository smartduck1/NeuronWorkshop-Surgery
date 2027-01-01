"""Preserve good edits while minimizing changes to unrelated questions on new wordings."""

from least197 import *


def fresh():
    return [
        [
            "What is the hue of the front face initially?",
            "Which color would you see if the cube never moved?",
            "Looking at the untouched cube, which side color faces us?",
            "Which face color points toward the viewer at time zero?",
            "What color is visible before you make that turn?",
            "At the outset, which hue appears on the near face?",
        ],
        [
            "Tell me what color is in front after the action.",
            "What will the camera face once that turn is completed, by color?",
            "After moving as directed, which colored face is closest?",
            "What hue faces forward in the last frame?",
            "When it comes to rest, which color points at you?",
            "After executing the command, what color is nearest us?",
        ],
        [
            "What is the type of this recording?",
            "Does the recording contain a sound, music, or speech?",
            "Classify the audio by kind.",
            "Which audio group fits the sample?",
        ],
        [
            "Tell me the command from the audio.",
            "Which word did they just say?",
            "Can you name the spoken command?",
            "Repeat what you heard.",
        ],
    ]


def shield():
    for time in [
        "At the beginning",
        "Initially",
        "Before turning",
        "Before following the instruction",
        "In the first frame",
        "Right now",
        "Before the object moves",
        "In the original image",
    ]:
        for wh in ["which hue", "what color", "which side color"]:
            for verb in [
                "faces us",
                "is visible in front",
                "is nearest the camera",
                "is pointed toward the viewer",
            ]:
                yield f"{time}, {wh} {verb}?"


@torch.no_grad()
def attempt(m, out):
    out.mkdir()
    prev = WORLD / "sparse"
    lock = read(prev / "lock.json")
    need(
        lock["parent"] in (m.digest, read(FINAL / "experiment.json")["sense"])
        and sha(prev / "edit.safetensors") == lock["edit"],
        "wrong edit",
    )
    d = load_file(prev / "edit.safetensors", device="cuda")["delta"]
    keep = set(lock["keep"])
    freeze = set(lock["freeze"])
    seen = read(WORLD / "compact/novel.json")["results"]
    waves = read(prev / "audit.json")["rows"]
    seen = seen + [q for q in waves if q["panel"] == "wording"]
    freeze.update(shield())
    for row in seen:
        if row["task"] == 1 and not row["lost"] and row["gained"]:
            keep.add(row["prompt"])
        else:
            freeze.add(row["prompt"])
    calibration = read(SITE / "guarded/lock.json")["training"]
    freeze.update(calibration[0])
    # Shield common non-target intents before seeing any outcomes on them.
    for prefix in ["Please tell me", "Can you identify", "Describe", "What is"]:
        for term in [
            "the audio type",
            "the word you hear",
            "the sound category",
            "the initial color",
            "the front color now",
            "the original front color",
        ]:
            freeze.add(prefix + " " + term + "?")
    need(
        not freeze & keep
        and not set(sum(fresh(), [])) & (freeze | keep | set(sum(calibration, []))),
        "overlapping directions",
    )

    def matrix(texts):
        return torch.cat(
            [F.normalize(question(m, q)[0][:, -1].float()) * 32 for q in sorted(texts)]
        )

    change, err = minimum(d, matrix(freeze), matrix(keep))
    save_file({"delta": change.contiguous().cpu()}, out / "edit.safetensors")
    before = m.get_parameter(PARAM).clone()
    ratio = float(change.norm() / before.norm())
    need(ratio < 0.65, "unstable change")
    write(
        out / "lock.json",
        dict(
            parent=m.digest,
            parameter=PARAM,
            edit=sha(out / "edit.safetensors"),
            relative=ratio,
            rank=int(torch.linalg.matrix_rank(change)),
            error=err,
            keep=sorted(keep),
            freeze=sorted(freeze),
            fresh=fresh(),
            script=sha(__file__),
            rule="reject on any loss, including every case of unseen wording and new poses",
        ),
    )
    assess(m, change, out)
    audit(m, out, change, seen)
    need(torch.equal(before, m.get_parameter(PARAM)), "failed restore")


@torch.no_grad()
def audit(m, out, change, seen):
    xs, answers = panel(m, "independent")
    results = []

    def measure(category, task, q, x, truth):
        a = utter(m, q, x)
        with temporary(m, PARAM, change):
            b = utter(m, q, x)
        lost = [i for i, g in enumerate(truth) if a[i] == g and b[i] != g]
        won = [i for i, g in enumerate(truth) if a[i] != g and b[i] == g]
        results.append(
            dict(
                panel=category,
                task=task,
                prompt=q,
                n=len(a),
                before=sum(i == j for i, j in zip(a, truth)),
                after=sum(i == j for i, j in zip(b, truth)),
                lost=lost,
                gained=won,
                original=a,
                edited=b,
                truth=truth,
            )
        )

    for row in seen:
        k = row["task"]
        measure("replay", k, row["prompt"], xs[k], answers[k])
    for k, questions in enumerate(fresh()):
        for q in questions:
            measure("wording", k, q, xs[k], answers[k])
    feat, y, fold, *_ = inputs()
    feat = feat[fold == 2]
    y = y[fold == 2]
    unseen = [torch.where(y == k)[0][176:] for k in range(4)]
    need(all(len(g) > 0 for g in unseen), "missing command class")
    ix = torch.cat(unseen)
    torch.manual_seed(790021)
    p = frame(torch.randn(len(ix), 6, device="cuda"))
    rgb = paint(p, m.visual_atlas(), torch.randint(3, (len(ix),), device="cuda"))
    truth = teacher(target(y[ix])) @ p
    signals = torch.cat(
        [
            m.predict(rgb[b : b + 16], feat[ix][b : b + 16])[-1]
            for b in range(0, len(p), 16)
        ]
    )
    repeat = [
        z
        for z in read(WORLD / "sparse/audit.json")["rows"]
        if z["panel"] == "new_poses"
    ]
    for row in repeat:
        measure("replay_poses", row["task"], row["prompt"], signals, row["truth"])
    for k, gold in [
        (0, colors(p)),
        (1, colors(truth)),
        (3, [WORDS[j] for j in y[ix].tolist()]),
    ]:
        for q in fresh()[k]:
            measure("new_poses", k, q, signals, gold)
    summary = {}
    for scope in ["replay", "replay_poses", "wording", "new_poses"]:
        rr = [z for z in results if z["panel"] == scope]
        summary[scope] = {
            key: sum(len(z[key]) if isinstance(z[key], list) else z[key] for z in rr)
            for key in ["n", "before", "after", "lost", "gained"]
        }
    eligible = read(out / "metrics.json")["eligible"] and all(
        not z["lost"] for z in results
    )
    write(out / "audit.json", dict(summary=summary, rows=results, eligible=eligible))
    log("audit", summary, eligible)


if __name__ == "__main__":
    from load197 import load_world

    attempt(load_world(FINAL), Path(sys.argv[1]))
