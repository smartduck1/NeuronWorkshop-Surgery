"""The host writes coordinates. The parser can reject malformed output but cannot move objects."""

from base195 import *
from studio194 import *
import re


@torch.inference_mode()
def chat(m, question, limit=180, sample=False, seed=0):
    prompt = (
        "<|im_start|>user\n"
        + question
        + "<|im_end|>\n<|im_start|>assistant\n<think></think>"
    )
    ids = torch.tensor(
        [m.tokenizer.encode(prompt, add_special_tokens=False).ids], device="cuda"
    )
    if sample:
        torch.manual_seed(seed)
    kw = dict(temperature=0.45, top_p=0.92) if sample else {}
    t = tick()
    a = m.generate(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        max_new_tokens=limit,
        do_sample=sample,
        pad_token_id=11,
        eos_token_id=[2, 11],
        use_cache=True,
        **kw,
    )[0, len(ids[0]) :].tolist()
    return dict(
        text=m.tokenizer.decode(a[:-1] if a[-1] in (2, 11) else a).strip(),
        tokens=a,
        time=tick() - t,
        complete=a[-1] in (2, 11),
    )


def instruction(d):
    return (
        "Plan one illustration on a "
        + str(d["width"])
        + " wide by "
        + str(d["height"])
        + " high canvas. X increases right and Y increases down. You choose all coordinates. Keep every object entirely visible, separated, and use the available space. Respect the brief.\n"
        + d["brief"]
        + "\nObjects in order\n"
        + "\n".join(
            str(i + 1)
            + " "
            + k["color"]
            + " "
            + k.get("shape", k.get("text", ""))
            + " (field size "
            + str(k["size"])
            + " pixels)"
            for i, k in enumerate(d["objects"])
        )
    )


def request(d, notes=""):
    return (
        instruction(d)
        + notes
        + "\nReturn one line per object in that order. Each line contains exactly two integer center coordinates X Y. Only output these pairs. No numbering or explanation."
    )


def parse_xy(text, d):
    lines = [
        s.strip()
        for s in text.strip().splitlines()
        if s.strip() and not s.startswith(chr(96) * 3)
    ]
    coords = []
    for line in lines:
        match = re.fullmatch(r"[\[(]?\s*(-?\d+)\s*[, ]\s*(-?\d+)\s*[\])]?", line)
        need(match is not None, "bad pair " + str(line[:50]))
        coords.append([int(i) for i in match.groups()])
    need(len(coords) == len(d["objects"]), "wrong number of pairs")
    need(
        all(0 <= x < d["width"] and 0 <= y < d["height"] for x, y in coords),
        "out of canvas",
    )
    return coords


def layout(d, xy):
    need(len(xy) == len(d["objects"]), "missing object")
    return dict(
        canvas=[d["width"], d["height"]],
        items=[dict(k, at=z) for k, z in zip(d["objects"], xy)],
    )


def probe(out):
    out.mkdir()
    m = load_studio(PARENT)
    d = read("first.json")
    for i in range(2):
        p = request(d)
        a = chat(m, p, 110, sample=bool(i), seed=195 + i)
        log(i, a["text"], a["time"])
        write(out / f"{i}.json", dict(model=m.digest, question=p, **a))


if __name__ == "__main__":
    probe(Path(sys.argv[1]))
