"""Record a complete draft and revision from the native Dory LM. Critiques see a pixel-derived description."""

from propose195 import *
from sight195 import Reader
from paint193 import save_image
from PIL import Image


def validate_brief(d):
    need(
        isinstance(d, dict)
        and set(d) == {"brief", "objects", "width", "height"}
        and 0 < len(d["brief"]) < 1200,
        "brief format",
    )
    need(
        1 <= len(d["objects"]) <= 8
        and len({a["color"] for a in d["objects"]}) == len(d["objects"]),
        "use distinct colors in this experiment",
    )
    need(
        all(
            type(d[k]) is int and d[k] % 8 == 0 and 200 <= d[k] <= 1024
            for k in ["width", "height"]
        ),
        "invalid dimensions",
    )
    for a in d["objects"]:
        need(
            set(a) == {"color", "shape", "size"}
            and a["shape"] in SHAPES
            and a["color"] in COLORS
            and type(a["size"]) is int
            and 75 <= a["size"] <= 300,
            "supply only color, shape and size per object",
        )


@torch.no_grad()
def batch(m, questions, limit=76, seed=None):
    seq = [
        m.tokenizer.encode(
            "<|im_start|>user\n"
            + p
            + "<|im_end|>\n<|im_start|>assistant\n<think></think>",
            add_special_tokens=False,
        ).ids
        for p in questions
    ]
    n = max(map(len, seq))
    mask = torch.tensor([[0] * (n - len(s)) + [1] * len(s) for s in seq], device="cuda")
    ids = torch.tensor([[11] * (n - len(s)) + s for s in seq], device="cuda")
    if seed is not None:
        torch.manual_seed(seed)
    kw = dict(temperature=0.40, top_p=0.92) if seed is not None else {}
    t = tick()
    out = m.generate(
        input_ids=ids,
        attention_mask=mask,
        max_new_tokens=limit,
        do_sample=seed is not None,
        pad_token_id=11,
        eos_token_id=[2, 11],
        use_cache=True,
        **kw,
    )[:, n:]
    results = []
    for tok, text in zip(out.tolist(), questions):
        end = next((i for i, a in enumerate(tok) if a in (2, 11)), len(tok))
        results.append(
            dict(
                question=text,
                text=m.tokenizer.decode(tok[:end]).strip(),
                tokens=tok[:end],
                complete=end < len(tok),
                batch_seconds=tick() - t,
            )
        )
    return results


def feedback(xy, measure):
    s = (
        "\nReview your first plan in object order: "
        + " / ".join(str(x) + " " + str(y) for x, y in xy)
        + "."
    )
    if measure is not None:
        s += "\nObserved from the rendered pixels, with approximate center and visible bounds [left,top,right,bottom]. Joined or hidden objects may be missing or mislabeled."
        for k, v in measure.items():
            s += (
                "\n"
                + k
                + " "
                + v["shape"]
                + " center "
                + str(v["x"])
                + " "
                + str(v["y"])
                + " bounds "
                + str(v["box"])
            )
    return (
        s
        + "\nCorrect any clipped, merged, misplaced or misaligned objects. Preserve good placements. Give your best revised list."
    )


def render(c, r, d, response, file):
    result = dict(response)
    try:
        need(response["complete"], "incomplete answer")
        xy = parse_xy(response["text"], d)
    except ValueError as e:
        result.update(error=str(e), valid=False)
        return result
    x = c.image(layout(d, xy))
    save_image(x, file)
    # Read the actual PNG back. No coordinate or identity data crosses this boundary.
    b = (
        torch.from_numpy(np.array(Image.open(file).convert("RGB")))
        .cuda()
        .permute(2, 0, 1)
        .float()
        / 255
    )
    result.update(valid=True, xy=xy, seen=r.observe(b), png=sha(file))
    return result


def run(out, briefs, reps=2, audit=True, folder=PARENT):
    for d in briefs.values():
        validate_brief(d)
    out.mkdir()
    obs = WORK / "observer/reader.safetensors"
    need(sha(obs) == read(WORK / "observer/results.json")["reader"], "wrong observer")
    protocol = dict(
        host=read(folder / "experiment.json")["model"],
        reader=sha(obs),
        briefs=briefs,
        reps=reps,
        seeds=[None, 195],
        conditions=["draft", "seeing", "reflect", "swapped"]
        if audit
        else ["draft", "seeing"],
        code=sha(__file__),
    )
    if audit:
        protocol["judge"] = sha(WORK / "judge.json")
    write(out / "protocol.json", protocol)
    m = load_studio(folder)
    c = m.canvas()
    reader = Reader(load_file(obs, device="cuda"), m.branch("vision"))
    log("loaded")
    names = list(briefs)
    total = []
    for rep in range(reps):
        for start in range(0, len(names), 4):
            keys = names[start : start + 4]
            ds = [briefs[k] for k in keys]
            trial = out / f"r{rep}-{start:02}"
            trial.mkdir()
            qs = [request(d) for d in ds]
            native = batch(m, qs, limit=90, seed=195 + start if rep else None)
            rows = [
                dict(
                    case=k,
                    rep=rep,
                    draft=render(c, reader, d, b, trial / (k + "-draft.png")),
                )
                for k, d, b in zip(keys, ds, native)
            ]
            write(trial / "initial.json", rows)
            log(
                "draft",
                trial,
                [row["draft"].get("xy", row["draft"].get("error")) for row in rows],
            )
            # Invalid responses are counted as failures and never replaced by hand.
            valid = [i for i, row in enumerate(rows) if row["draft"]["valid"]]
            for mode in protocol["conditions"][1:]:
                if not valid:
                    break
                questions = []
                for j, i in enumerate(valid):
                    raw = rows[i]["draft"]
                    other = rows[valid[(j + 1) % len(valid)]]["draft"]
                    report = dict(
                        seeing=raw["seen"], reflect=None, swapped=other["seen"]
                    )[mode]
                    questions.append(request(ds[i], feedback(raw["xy"], report)))
                revised = batch(m, questions, limit=90)
                for i, x in zip(valid, revised):
                    rows[i][mode] = render(
                        c, reader, ds[i], x, trial / (keys[i] + "-" + mode + ".png")
                    )
                write(trial / (mode + ".json"), rows)
                log(mode, trial, [r.get(mode, {}).get("valid") for r in rows])
            total.extend(rows)
    write(out / "runs.json", total)


if __name__ == "__main__":
    if len(sys.argv) == 2:
        run(Path(sys.argv[1]), read(WORK / "briefs.json"))
    else:
        run(Path(sys.argv[1]), {"custom": read(sys.argv[2])}, 1, False)
