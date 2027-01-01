"""Self-contained viewer of all paired questions. No model, service, microphone or internet used."""

from panel200 import *
import base64, zipfile


def b64(x):
    return base64.b64encode(x).decode("ascii")


def create(report, out):
    data = load_file(LAB200 / "paired/panel.safetensors")
    meta = read(report / "protocol.json")
    classes = meta["panel"]["classes"]
    summary = read(report / "summary.json")
    photo = np.load(PHOTO / "photos.npz")["image"]
    rows = read(SOUND / "recordings/speech.json")["records"]
    samples = []
    waves = {}
    with zipfile.ZipFile(SOUND / "commands.zip") as z:
        for i in range(0, 600, 2):
            voices = data["test_voices"][i : i + 2].tolist()
            for k in voices:
                if k not in waves:
                    waves[k] = b64(z.read(rows[k]["key"]))
            samples.append(
                dict(
                    photos=[
                        b64(photo[p].tobytes()) for p in data["test_images"][i].tolist()
                    ],
                    voices=voices,
                    truth=[classes[k] for k in data["test_y"][i].tolist()],
                )
            )
    answers = {k: read(report / (k + ".json")) for k in meta["arms"]}
    need(
        meta["panel"]["panel"] == read(LAB200 / "paired/lock.json")["panel"],
        "wrong panel",
    )
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(PARENT200 / "tokenizer.json"))
    tokens = [tok.encode(" " + s, add_special_tokens=False).ids[0] for s in classes]
    for name, entry in answers.items():
        need(len(entry["tokens"]) == len(entry["words"]) == 600, "incomplete answers")
        entry["correct"] = [
            t == tokens[j]
            for t, j in zip(entry["tokens"], data["test_target"].tolist())
        ]
        need(sum(entry["correct"]) == summary["arms"][name]["hits"], "score drift")
    payload = json.dumps(
        dict(samples=samples, waves=waves, answers=answers),
        ensure_ascii=True,
        separators=(",", ":"),
    ).replace("<", "\\u003c")
    with out.open("x", encoding="utf-8") as f:
        f.write(
            Path(__file__)
            .with_name("gallery200.html")
            .read_text(encoding="utf-8")
            .replace("__PAYLOAD__", payload)
        )
    print(out, len(samples), len(waves))


if __name__ == "__main__":
    create(*map(Path, sys.argv[1:]))
