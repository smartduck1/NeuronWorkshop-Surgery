from host200 import *
from collections import defaultdict

LAYERS = [1, 3, 7, 10, 15, 19, 24, 27, 28, 30, 32, 33, 34, 35]


def prompts():
    return (
        [r["prompt"] for r in read(FLOW / "mapped/map.json")]
        + [
            r["answer"]
            for r in read(STUDY.parent / "franken191/functions.json")["combined"]
            if r.get("answer")
        ]
        + read(STUDY / "capture/language.json")["styles"][::4]
    )


def text_batches(tok, lines):
    ids = []
    for t in lines:
        ids += tok.encode(t + "\n", add_special_tokens=False).ids
    return torch.tensor(ids[: len(ids) // 48 * 48], device="cuda").view(-1, 48)


def dataset():
    a = LAB200 / "paired"
    need(
        sha(a / "panel.safetensors") == read(a / "lock.json")["panel"], "stimulus drift"
    )
    return load_file(a / "panel.safetensors")


@torch.no_grad()
def capture(m, x, taps, words=False, batch=96, logits=False):
    store = defaultdict(list)
    seen = {}

    def hook(i):
        def tap(layer, args):
            j = seen.get(i, 0)
            seen[i] = j + 1
            store[f"b{i}v{j}"].append(args[0].reshape(-1, 2560).cpu())

        return tap

    handles = [m.model.layers[i].mlp.register_forward_pre_hook(hook(i)) for i in taps]
    try:
        for chunk in x.split(batch):
            seen.clear()
            kw = (
                dict(input_ids=chunk.cuda())
                if words
                else dict(inputs_embeds=chunk[:, None].cuda().half())
            )
            z = m.model(**kw, use_cache=False).last_hidden_state
            store["out"].append(z.reshape(-1, 2560).cpu())
            if logits:
                store["ids"].append(
                    torch.cat(
                        [
                            m.lm_head(y).argmax(-1).cpu()
                            for y in z.reshape(-1, 2560).split(64)
                        ]
                    )
                )
    finally:
        for h in handles:
            h.remove()
    return {k: torch.cat(v) for k, v in store.items()}


def run(out):
    out.mkdir()
    data = dataset()
    m, tok = load_host(PARENT200)
    log("loaded")
    xs = text_batches(tok, prompts())
    vals = capture(m, xs, LAYERS, True, 6, True)
    vals["tokens"] = xs.cpu()
    save_file(vals, out / "controls.safetensors")
    log("controls", xs.shape)
    for name in ["dev", "train"]:
        values = capture(m, data[name + "_x"], LAYERS, False, 128, True)
        save_file(values, out / (name + ".safetensors"))
        log("written", name, values["out"].shape)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
