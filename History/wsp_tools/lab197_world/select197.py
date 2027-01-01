"""Preserve good edits while minimizing changes to unrelated questions on new wordings."""

from least197 import *


def fresh():
    return [
        [
            "Which color is facing the viewer at the start?",
            "As the cube sits now what is the front color?",
            "Before moving it, tell me the front face color.",
            "Look at the first view. What color is facing forward?",
            "Initially, which hue is pointed towards us?",
        ],
        [
            "What color will you be looking at when the turn ends?",
            "Once the cube stops, what color faces you?",
            "Which color becomes visible in front when the cube turns?",
            "Name the front color in the resulting view.",
            "Finish the turn. Which hue is facing the viewer?",
        ],
        [
            "Is the sample music, speech or a sound?",
            "What category of audio do we have here?",
            "What kind of sound clip is this?",
        ],
        [
            "Repeat the spoken word.",
            "Which command is being spoken here?",
            "Can you tell me the word in the recording?",
        ],
    ]


@torch.no_grad()
def attempt(m, out):
    out.mkdir()
    prev = WORLD / "compact"
    lock = read(prev / "lock.json")
    need(
        lock["parent"] in (m.digest, read(FINAL / "experiment.json")["sense"])
        and sha(prev / "edit.safetensors") == lock["edit"],
        "wrong edit",
    )
    d = load_file(prev / "edit.safetensors", device="cuda")["delta"]
    keep = set(lock["keep"])
    freeze = set(lock["freeze"])
    seen = read(prev / "novel.json")["results"]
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
    for k, gold in [
        (0, colors(p)),
        (1, colors(truth)),
        (3, [WORDS[j] for j in y[ix].tolist()]),
    ]:
        for q in fresh()[k]:
            measure("new_poses", k, q, signals, gold)
    summary = {}
    for scope in ["replay", "wording", "new_poses"]:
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


def resume(m, out):
    lock = read(out / "lock.json")
    need(
        not (out / "audit.json").exists()
        and lock["parent"] == m.digest
        and sha(out / "edit.safetensors") == lock["edit"]
        and sha(out / "lock.json") == read(out / "metrics.json")["lock"],
        "audit path or provenance",
    )
    change = load_file(out / "edit.safetensors", device="cuda")["delta"]
    write(
        out / "resume.json",
        dict(
            source=sha(__file__),
            reason="Use all remaining deduplicated clips after offset 176. Original balanced split required eight per class, one had seven. No change to weights or questions.",
        ),
    )
    audit(m, out, change, read(WORLD / "compact/novel.json")["results"])


if __name__ == "__main__":
    from load197 import load_world

    (resume if "--resume" in sys.argv else attempt)(
        load_world(FINAL), Path(sys.argv[1])
    )
