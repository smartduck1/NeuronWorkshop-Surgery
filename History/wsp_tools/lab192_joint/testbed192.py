"""Predefined held-out sentence panel, text retention, generated answers and an intervention scan on the combined model."""

from joint192 import *
from render192 import states, condition, Tied, synth
from end_to_end import text_states, free
from functional import grade
from melded import wiring, signal, digit_ids
from media import generate
import gc

CASES = [
    "The brass key is hidden under a yellow umbrella.",
    "After lunch, Maya took the narrow path through the forest.",
    "Would you like some fresh bread with your soup?",
    "We measured the temperature twice before opening the door.",
    "I counted eleven green bottles and twenty blue cups.",
    "Can you hear the rain tapping on the glass?",
    "A quiet voice read the final chapter at midnight.",
    "Please leave the parcel beside the wooden gate.",
    "The train leaves at six and arrives just before noon.",
    "First open the map, then follow the river south.",
    "Two pairs of shoes cost less than one winter jacket.",
    "An astronaut planted tiny purple flowers on the moon.",
]
QUESTIONS = [
    "What is nine plus six?",
    "Why does ice float on liquid water?",
    "What is the capital of Japan?",
    "Invent a short sentence about a fox and a lighthouse.",
]


def item(m, t, plan, w, text, j, root):
    v = torch.tensor([char_ids(t, formatted(text))], device="cuda")
    hidden = states(m, v)
    rows = []
    for name in ["fitted", "repeat", "early", "blend"]:
        start = time.monotonic()
        z = condition(hidden, w, "fitted" if name == "repeat" else name)
        voice = (0, 3, 6, 9)[j % 4]
        seed = 7119 + j + (400 if name == "repeat" else 0)
        tied = Tied(m)
        y, score = synth(plan, w, z, seed=seed, voice=voice, shared=tied)
        file = f"{j:02}-{name}.wav"
        save_audio(root / file, y)
        rows.append(
            dict(
                score,
                mode=name,
                seconds=time.monotonic() - start,
                i=j,
                file=file,
                seed=seed,
                voice=voice,
                text=text,
                ops=tied.calls,
            )
        )
    return rows


def language(m):
    t = m.tokenizer
    data = {"model": m.digest}
    old = read(PRIOR / "guarded.json")
    data["numeric"] = free(m, t)
    data["numeric_match"] = sum(
        x == y for x, y in zip(data["numeric"], old["both"]["free"])
    )
    h, y = text_states(m)
    pred = torch.cat([m.lm_head(x).argmax(1) for x in h.split(48)])
    data["english"] = pred.tolist()
    data["correct"] = int((pred == y).sum())
    codes = grade(m, t)
    previous = read(PRIOR / "functions.json")["combined"]
    data.update(
        functions=codes,
        pass_n=sum(c["score"]["ok"] == True for c in codes),
        code_match=sum(x["answer"] == z["answer"] for x, z in zip(codes, previous)),
    )
    samples = np.load(PRIOR / "bank.npz")
    ix = (samples["spec"][:, 1] == 2) & (samples["spec"][:, 0] < 2)
    spec = samples["spec"][ix]
    p = signal(m, t, spec, samples["data"][ix])[:, :10].argmax(1).cpu().numpy()
    data["old_digits"] = [
        int(((p == spec[:, 2]) & (spec[:, 0] == j)).sum()) for j in range(2)
    ]
    return data


@torch.inference_mode()
def evaluate(host, root):
    need(not root.exists(), "fresh output")
    root.mkdir()
    start = time.monotonic()
    m = load_joint(host)
    print("single checkpoint loaded", m.digest, time.monotonic() - start, flush=True)
    t = m.tokenizer
    w = m.weights()
    rows = []
    for j, text in enumerate(CASES):
        r = item(m, t, m.plan, w, text, j, root)
        rows += r
        write(root / f"set-{j:02}.json", r)
        print(j, r[0]["ops"], r[0]["duration"], flush=True)
    write(root / "panel.json", rows)
    answers = []
    for j, q in enumerate(QUESTIONS):
        try:
            wave, report = m.speak_answer(q, seed=8008 + j, voice=(0, 3, 6, 9)[j])
            report.update(file=f"answer-{j}.wav", mode="answer")
            save_audio(root / report["file"], wave)
            print("answer", j, report["text"], flush=True)
            answers.append(report)
        except ValueError as exc:
            print("refused", q, str(exc), flush=True)
            answers.append(dict(prompt=q, text="", mode="answer", error=str(exc)))
    write(root / "answers.json", answers)
    proof = language(m)
    write(root / "language.json", proof)
    print(
        "retention",
        proof["numeric_match"],
        proof["code_match"],
        proof["pass_n"],
        proof["old_digits"],
        flush=True,
    )


if __name__ == "__main__":
    evaluate(*(Path(x) for x in sys.argv[1:]))
