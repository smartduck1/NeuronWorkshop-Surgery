"""Second candidate protects original and previously measured hearing questions, with new unseen context probes."""

from branch196 import PARAM
from load196 import *
from fit_ears196 import inputs, target
from fit_turn196 import teacher
from bench196 import colors
from prompts196 import curriculum, tests
from intervene196 import protected_edit, temporary
import audit195


def reserve():
    return [
        [
            "At the outset, which face color do you see?",
            "Name the visible color prior to the spin.",
            "Which hue is pointing towards us before the command?",
            "What is the starting color facing the observer?",
        ],
        [
            "Once it has rotated, what is the color in front?",
            "Which hue is facing out at the end of this turn?",
            "Where it stops, what color is pointing at us?",
            "Which color comes to the front once the instruction has been carried out?",
        ],
        [
            "Identify this audio category.",
            "Is the clip sound, speech or music?",
            "Which category does the recording belong to?",
        ],
        [
            "Say back the instruction.",
            "Which command was in the clip?",
            "Can you tell me the word that was said?",
        ],
    ]


@torch.no_grad()
def fit_guarded(m, out):
    out.mkdir()
    original = read(SITE / "exchange/protocol.json")["questions"]
    old = tests()
    prior = ["After rotating, which color will be nearest the viewer?"]
    calibration = curriculum()[:2]
    calibration[0] += [
        "At first, what is the color?",
        "What was the initial color facing us?",
        "Right now, what color is in front of you?",
        "Show me the face color of the cube before it turns.",
        "Which side is closest to the camera at the beginning, by color?",
    ]
    calibration[1] += [
        "Predict the color facing out when it stops.",
        "Which color will be closer when the cube has turned?",
        "What will the color be in the final view?",
        "Following a turn of the cube what do you predict the frontal color will be?",
        "Show me the face color that will replace the first one after motion.",
    ]
    protected = sum(original, []) + sum(old[2:], [])
    test = reserve()
    strings = (
        protected + sum(calibration, []) + sum(old[:2], []) + prior + sum(test, [])
    )
    need(len({s.casefold() for s in strings}) == len(strings), "duplicate question")

    def x(s):
        return F.normalize(question(m, s)[0][:, -1].float()) * 32

    w = m.get_parameter(PARAM)
    anchor = torch.cat([x(s) for s in protected])
    requests = torch.cat([x(s) for s in sum(calibration, [])])
    wanted = torch.cat(
        [
            (anchor[i * 3 : i * 3 + 3] @ w.T)
            .mean(0, keepdim=True)
            .expand(len(group), -1)
            for i, group in enumerate(calibration)
        ]
    )
    delta, proof = protected_edit(w, requests, wanted, anchor, ridge=0.8, limit=0.8)
    save_file({"delta": delta.cpu().contiguous()}, out / "edit.safetensors")
    write(
        out / "lock.json",
        dict(
            model=m.digest,
            parameter=PARAM,
            training=calibration,
            protected=protected,
            prior=old,
            novel=test,
            info=proof,
            sha=sha(out / "edit.safetensors"),
            source=sha(__file__),
            criteria="experimental, no default change if any correct held-out response is lost",
        ),
    )
    return delta


@torch.no_grad()
def assess(m, delta, out):
    lock = read(out / "lock.json")
    pool, y, fold, *_ = inputs()
    pool = pool[fold == 2]
    y = y[fold == 2]
    previous = read(SITE / "checks/paired.json")
    results = []
    for mode in ["prior", "new"]:
        if mode == "prior":
            ix = previous["which"]
            p = torch.tensor(previous["poses"], device="cuda")
            cases = (
                [(j, s, "anchor") for j, s in enumerate(ASK)]
                + [(j, s, "prior") for j, g in enumerate(tests()) for s in g]
                + [
                    (
                        1,
                        "After rotating, which color will be nearest the viewer?",
                        "failure",
                    )
                ]
            )
            kinds = torch.arange(80, device="cuda").repeat(4) % 3
        else:
            torch.manual_seed(196911)
            ix = torch.cat([torch.where(y == k)[0][80:144] for k in range(4)])
            need(
                len(ix) == 256 and set(ix.tolist()).isdisjoint(previous["which"]),
                "same commands",
            )
            p = frame(torch.randn(256, 6, device="cuda"))
            kinds = torch.randint(3, (256,), device="cuda")
            cases = [(j, s, "new") for j, g in enumerate(reserve()) for s in g]
        labels = y[ix]
        q = teacher(target(labels)) @ p
        image = paint(p, m.visual_atlas(), kinds)
        x = pool[ix]
        payload = torch.cat(
            [
                m.predict(image[j : j + 20], x[j : j + 20])[-1]
                for j in range(0, len(image), 20)
            ]
        )
        truth = [
            colors(p),
            colors(q),
            ["speech"] * len(p),
            [WORDS[j] for j in labels.tolist()],
        ]
        if mode == "new":
            # Evaluate the audio-kind questions on balanced real recordings from all three categories.
            jx = torch.cat(
                [
                    torch.where((y >= a) & (y < b))[0][-72:]
                    for a, b in [(0, 8), (8, 18), (18, 28)]
                ]
            )
            layer = m.model.layers[19]
            tags = layer.hearing(layer.mlp, pool[jx])[0]
            domains = compose(p[:216], q[:216], tags)
            truth[2] = ["speech"] * 72 + ["sound"] * 72 + ["music"] * 72
        for j, s, tag in cases:
            batch = domains if mode == "new" and j == 2 else payload
            before = utter(m, s, batch)
            with temporary(m, PARAM, delta):
                after = utter(m, s, batch)
            a = [v == g for v, g in zip(before, truth[j], strict=True)]
            b = [v == g for v, g in zip(after, truth[j], strict=True)]
            wins = [i for i in range(len(a)) if b[i] and not a[i]]
            losses = [i for i in range(len(a)) if a[i] and not b[i]]
            results.append(
                dict(
                    task=j,
                    group=tag,
                    question=s,
                    n=len(batch),
                    before=sum(a),
                    after=sum(b),
                    wins=wins,
                    losses=losses,
                    baseline=before,
                    edited=after,
                    truth=truth[j],
                )
            )
            log(tag, j, sum(a), sum(b), len(losses))
    write(
        out / "effects.json",
        dict(
            rows=results,
            eligible=all(not r["losses"] for r in results)
            and any(r["wins"] for r in results),
            lock=sha(out / "lock.json"),
        ),
    )


if __name__ == "__main__":
    m = load_sense()
    out = Path(sys.argv[1])
    change = fit_guarded(m, out)
    assess(m, change, out)
    audit195.run(m, out / "retention")
