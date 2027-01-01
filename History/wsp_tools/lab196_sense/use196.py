"""Runtime for DorySense. The visual state and motion share a Dory MLP. A speech transcript never drives the motion."""

from load196 import *
from music194 import soundfile, sample, music_states, STYLES
from paint193 import save_image
from joint192 import save_audio
from PIL import Image
import argparse, zipfile, io


def image(file):
    with Image.open(file) as im:
        need(
            im.width == im.height and 32 <= im.width <= 4096,
            "provide a square, centered cube view",
        )
        a = np.asarray(im.convert("RGB"), dtype="float32") / 255.0
    return torch.tensor(a, device="cuda").permute(2, 0, 1)[None]


@torch.no_grad()
def act(m, observation, recording, out, style=0, ask=ASK[1]):
    need(not out.exists(), "choose a fresh output folder")
    need(0.15 <= len(recording) / 16000 <= 1.18, "use a short isolated direction")
    a = torch.tensor(window(recording), device="cuda")[None]
    before, after, heard, movement, payload = m.sense(observation, a)
    words = [utter(m, s, payload)[0] for s in [ASK[0], ask, ASK[3]]]
    winner = int(heard.argmax(1))
    names = WORDS + SOUNDS + STYLES
    out.mkdir(parents=True)
    save_image(observation[0], out / "input.png")
    with (out / "instruction.wav").open("xb") as f:
        wavfile.write(f, 16000, (recording.clip(-1, 1) * 32767).round().astype("<i2"))
    trace = dict(
        model=m.digest,
        question=ask,
        initial_word=words[0],
        future_word=words[1],
        heard_word=words[2],
        audio_tag=names[winner],
        action=movement[0].tolist(),
        before=before[0].tolist(),
        after=after[0].tolist(),
        valid_direction=winner < 4,
    )
    write(out / "trace.json", trace)
    if winner < 4:
        frame = paint(
            after, m.visual_atlas(), torch.tensor([style], device="cuda"), 768
        )[0]
        save_image(frame, out / "predicted.png")
        if words[1].isalpha() and words[1].isascii():
            audio, _ = m.speak(words[1], voice=2, seed=500)
            save_audio(out / "answer.wav", audio)
    log(out.name, names[winner], words)
    return trace


@torch.no_grad()
def respond_music(m, wave, out):
    need(len(wave) >= 20480, "at least 1.28 seconds")
    size = min(4, len(wave) // 20480)
    x = torch.tensor(wave[: size * 20480], device="cuda").view(size, -1)
    a = acoustic(m.recognizer.model.encoder, m.mel_bank, x).mean(0, keepdim=True)
    block = m.model.layers[19]
    logits, _ = block.hearing(block.mlp, a)
    scores = logits[:, 18:].softmax(-1)
    cond = scores @ music_states(m, STYLES).float()
    generated, _ = sample(m.music_parts(), cond, 200, 3751)
    out.mkdir()
    soundfile(out / "reply.wav", generated[0])
    write(
        out / "response.json",
        dict(
            model=m.digest,
            styles=STYLES,
            weights=scores[0].tolist(),
            tag=(WORDS + SOUNDS + STYLES)[int(logits.argmax())],
        ),
    )


@torch.no_grad()
def examples(m, out):
    out.mkdir()
    source = SITE / "checks/demo"
    view = image(source / "frame24.png")
    rows = read(SITE / "checks/audio.json")
    with zipfile.ZipFile(SITE / "commands.zip") as z:
        for i in range(4):
            key = rows["keys"][rows["actual"].index(i)]
            clip = mono(io.BytesIO(z.read(key)))
            act(m, view, clip, out / WORDS[i])
    respond_music(m, mono(source / "jazz.wav"), out / "music")
    # Preserve a direct byte comparison on the earlier internal imagery path.
    rgb, trace = m.imagine(**read(WORK / "request.json"))
    checks = []
    for i, v in enumerate(rgb):
        dest = out / f"previous{i}.png"
        save_image(v, dest)
        checks.append(sha(dest) == sha(WORK / "checks/example" / f"pass{i}.png"))
    write(out / "prior.json", dict(matches=checks, words=trace["words"]))
    log("prior imagery exact", checks)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode", choices=["turn", "transcribe", "music", "speak", "demo"]
    )
    parser.add_argument("out", type=Path)
    parser.add_argument("--wav", type=Path)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--text")
    parser.add_argument("--style", choices=FINISH, default="enamel")
    parser.add_argument("--model", type=Path, default=SENSE)
    args = parser.parse_args()
    need(not args.out.exists(), "choose a fresh output name")
    if args.mode in ["turn", "music", "transcribe"]:
        need(args.wav and args.wav.is_file(), "provide --wav")
    if args.mode == "turn":
        need(args.image and args.image.is_file(), "provide --image")
    if args.mode == "speak":
        need(args.text, "provide --text")
    m = load_sense(args.model)
    if args.mode == "turn":
        act(
            m,
            image(args.image),
            mono(args.wav),
            args.out,
            FINISH.index(args.style),
            args.text or ASK[1],
        )
    if args.mode == "transcribe":
        write(
            args.out,
            dict(
                text=m.transcribe(torch.tensor(mono(args.wav), device="cuda")),
                model=m.digest,
            ),
        )
    if args.mode == "music":
        respond_music(m, mono(args.wav), args.out)
    if args.mode == "speak":
        save_audio(args.out, m.speak(args.text, voice=1, seed=192)[0])
    if args.mode == "demo":
        examples(m, args.out)


if __name__ == "__main__":
    main()
