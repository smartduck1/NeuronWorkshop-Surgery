"""Extract model states and counterfactual responses. No test outcomes are fed to the update."""

from fit_clock198 import *


def extra():
    return [
        [
            "Tell me what color is at the near side now.",
            "Think about the first frame. What hue faces us?",
            "While the object is stationary, which side color do you see?",
            "Which color is facing you before you do anything?",
            "What is the current color at the front?",
            "What color did the camera see at the outset?",
            "Initially which shade is nearest us?",
            "Without making the move what side color can you see?",
        ],
        [
            "What color faces me after I do what the voice says?",
            "After the turn is finished, tell me the visible hue.",
            "What face color will the camera see when the movement is done?",
            "What color comes up front at the end of the rotation?",
            "After a spin, which color ends up closest?",
            "Once the command is followed what color will be in front?",
            "Which side color will point forward after we turn it?",
            "What shade should face the camera after the specified move?",
            "Once we finish the action which hue do we see?",
            "Which color will end up facing us when it stops moving?",
            "What color would be closest to me after I turn it?",
            "After doing that, what color will face the viewer?",
        ],
        [
            "What type of audio sample was that?",
            "Is the recording a sound, speech, or some music?",
            "Which category best describes the clip?",
            "What class of recording do we have?",
        ],
        [
            "Repeat the word that was spoken.",
            "Name the word you just heard.",
            "Which word is the voice saying?",
            "Say the instruction again.",
        ],
    ]


@torch.no_grad()
def run(m, folder):
    folder.mkdir()
    clock = load_clock()
    rows = prior()
    xs, ys = panel(m, "independent")
    poses = visual_cases(m)
    before = read(FLOW / "clock/lock.json")["training"]
    bank = [[q, t, "fit"] for q, t in training()] + [
        [q, r["task"], "known"] for q, r in {z["prompt"]: z for z in rows}.items()
    ]
    for key, group in [("fresh", reserved()), ("blind", blind()), ("extra", extra())]:
        for task, questions in enumerate(group):
            bank.extend([[q, task, key] for q in questions])
    need(not set(sum(extra(), [])) & set(before), "overlap")
    save_file(
        {
            "present": xs[0][:, :9].clone(),
            "future": xs[0][:, 9:18].clone(),
            "additional": poses[:, :18].clone(),
        },
        folder / "poses.safetensors",
    )
    exchange = m.model.layers[34].exchange
    data = []
    features = []
    for k, (q, t, split) in enumerate(bank):
        h = question(m, q)
        z = pooled(h[0])
        src = exchange.question[0](z[:, :2560] * 32)
        dst = src + F.linear(z[:, :2560] * 32, clock.change)
        v = exchange.question[1](src)
        w = exchange.question[1](dst)
        features.append(torch.cat([z, v, w, src, dst], 1).cpu())
        data.append(
            dict(
                prompt=q,
                task=t,
                split=split,
                gate=float(clock.score(z)),
                raw=float(clock.select(z - clock.center)),
                time=clock.timeline(z)[0].tolist(),
            )
        )
        if k % 60 == 0:
            log("mapped", k)
    save_file({"states": torch.cat(features)}, folder / "features.safetensors")
    write(folder / "map.json", data)
    log("mapped all", len(data))


if __name__ == "__main__":
    run(load_world(), Path(sys.argv[1]))
