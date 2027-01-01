"""Refit only the ordinary SiLU gates that open on unrelated language. No text/sensor branch at runtime."""

from literal200 import *
from check200 import unrelated


def corpus(tok):
    chunks = []
    for p in [
        STUDY / "GUIDE.md",
        STUDY / "Research-goals.md",
        FLOW / "GUIDE.md",
        SOUND / "GUIDE.md",
        PHOTO / "GUIDE.md",
        KIT200 / "WSP_GUIDE.md",
        KIT200 / "lab190_live/code_checks.py",
        KIT200 / "lab191_franken/native.py",
    ]:
        if p.is_file():
            chunks.append(text_batches(tok, [p.read_text(encoding="utf-8")])[:48])
    r = torch.Generator().manual_seed(200844)
    return torch.cat(chunks + [torch.randint(32, 110000, (44, 48), generator=r).cuda()])


def revise(layer, h, t, base):
    # Weighted squared hinge. Larger negative margin for ordinary language to keep half-precision SiLU quiet.
    X = torch.cat((h, -t))
    y = torch.cat((h.new_full((len(h),), 34.0), t.new_full((len(t),), 74.0)))
    G = decoder(X, y, 0.1)
    chol = torch.linalg.cholesky(
        X.T @ X + torch.eye(X.shape[1], device=X.device) * 0.06
    )
    for _ in range(150):
        e = (y - X @ G).clamp_min(0)
        G = G + torch.cholesky_solve((X.T @ e)[:, None], chol)[:, 0]
    log(
        "new gate",
        layer,
        "min train",
        float((h @ G).min()),
        "max control",
        float((t @ G).max()),
    )
    return G[None].expand_as(base).cpu().half().contiguous()


def refit(m, tok, cal, d, source, folder):
    folder.mkdir()
    state = patch(source)
    meta = read(source / "surgery.json")
    journal = operate(m, state)
    both = capture(m, d["train_x"], [7, 33, 34], False, 160)
    restore(m, journal)
    for i in [7, 33, 34]:
        key = f"{i}.gate_proj.weight"
        h = both[f"b{i}v0"].cuda().float()
        t = torch.cat([cached("controls", i), cal[f"b{i}v0"].cuda().float()])
        state[key] = revise(i, h, t, state[key])
    journal = operate(m, state)
    xs = unrelated(tok)
    output = capture(m, xs, [], True, 6, True)["ids"]
    pred = respond(m, d["dev_x"])
    restore(m, journal)
    meta["dev"] = score(pred, word_ids(tok), d, "dev")
    meta["previous"] = meta["weights"]
    meta["calibration"] = (
        "train plus local guides and random tokens. Revise shared gates 7, 33 and 34."
    )
    clone(source / "lineage.safetensors", folder / "lineage.safetensors")
    save_file(state, folder / "weights.safetensors")
    meta["weights"] = sha(folder / "weights.safetensors")
    write(folder / "surgery.json", meta)
    log(folder, meta["dev"])
    return output


def main():
    m, tok = load_host(PARENT200)
    d = dataset()
    x = corpus(tok)
    log("text", x.shape)
    cal = capture(m, x, [7, 33, 34], True, 7)
    ref = capture(m, unrelated(tok), [], True, 6, True)["ids"]
    for name in sys.argv[1:]:
        result = refit(m, tok, cal, d, Path(name), Path("steady_" + name))
        log(name, "drift", int((result != ref).sum()), len(ref))


if __name__ == "__main__":
    main()
