from record import *
from native import open_model
from safetensors.torch import save_file


def encoded(spec, raw, digits):
    x = inputs(spec, raw, digits).float()
    dev = digits.device
    modes, s, y, k = torch.as_tensor(spec, device=dev).T
    g = torch.Generator(device=dev).manual_seed(235748)
    markers = normal(torch.randn((4, 2560), device=dev, generator=g))
    frames = normal(torch.randn((6, 2560), device=dev, generator=g))
    x[:, 2440:2520] = 0
    # With generation use the entire digit token embedding. Never include the label when decoding observations.
    ix = modes >= 2
    x[ix] = normal(digits[y[ix]])
    x[modes == 2] += k[modes == 2, None].float() * 0.026 * frames[0]
    x[modes == 3] += frames[k[modes == 3]] * 0.8
    return normal(x + 0.83 * markers[modes]).half()


@torch.inference_mode()
def main(src, bank, dest):
    model, tok = open_model(src)
    ids = digit_ids(tok)
    d = np.load(bank)
    digits = model.model.embed_tokens.weight[ids].float()
    x = encoded(d["spec"], d["data"], digits)
    layers = [0, 7, 9, 19, 27, 31, 35]
    stash = {}

    def one(i):
        def save(m, args):
            stash.setdefault(i, []).append(args[0][:, -1].float().contiguous())

        return save

    hooks = [
        model.model.layers[i].mlp.register_forward_pre_hook(one(i)) for i in layers
    ]
    try:
        for b in x.split(128):
            prefix = model.model.embed_tokens.weight[ids[0]].expand(len(b), 1, -1)
            model.model(
                inputs_embeds=torch.cat([prefix, b[:, None]], 1), use_cache=False
            )
    finally:
        for h in hooks:
            h.remove()
    media = {
        str(i): torch.cat(values).cpu()
        for i, values in stash.items()
        if not 8 <= i < 28
    }
    for i in (9, 19, 27):
        media[str(i)] = torch.cat(stash[i][1::2]).cpu()
        media[str(i) + "a"] = torch.cat(stash[i][::2]).cpu()
    media["x"] = x.cpu().float()
    if Path(dest).exists():
        raise FileExistsError(dest)
    save_file(media, dest)
    print([v.shape for v in media.values()])


if __name__ == "__main__":
    main(*sys.argv[1:])
