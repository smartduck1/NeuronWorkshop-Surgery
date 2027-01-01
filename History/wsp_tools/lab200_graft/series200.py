from fit200 import *


def variant(state, mode, eye):
    out = state.copy()
    if mode in ("mute", "blind", "scramble_eye", "scramble_ear"):
        col = state["1.down_proj.weight"].clone()
        start, end = (
            (2 * eye, col.shape[1])
            if mode in ("mute", "scramble_ear")
            else (0, 2 * eye)
        )
        if mode.startswith("scramble"):
            for offset in range(start, end, eye):
                col[:, offset : offset + eye] = col[:, offset : offset + eye].roll(
                    71, 1
                )
        else:
            col[:, start:end] = 0
        out["1.down_proj.weight"] = col
    elif mode in ["native", "early", "bind", "write"]:
        return {
            k: v
            for k, v in out.items()
            if int(k.split(".")[0])
            != {"native": -1, "early": 1, "bind": 3, "write": 34}[mode]
        }
    else:
        raise ValueError(mode)
    return out


def dev(host, d, state, eye):
    m, tok = host
    ids = word_ids(tok)
    for mode in ["mute", "blind", "bind", "early"]:
        undo = operate(m, variant(state, mode, eye))
        pred = respond(m, d["dev_x"])
        log(mode, score(pred, ids, d, "dev"))
        restore(m, undo)


if __name__ == "__main__":
    host = load_host(PARENT200)
    d = dataset()
    for name in sys.argv[1:]:
        if Path(name).exists():
            s = patch(name)
            n = read(Path(name) / "surgery.json")["blocks"]["1"]["vision_width"]
        else:
            n = 4096 if "large" in name else 2048
            s = main(
                argparse.Namespace(
                    out=name,
                    eye=n,
                    ear=min(n // 2, 1536),
                    strength=4.0,
                    random="null" in name,
                    readreg=0.14,
                ),
                host,
            )
        dev(host, d, s, n)
