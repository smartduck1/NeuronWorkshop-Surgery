from record import *
from safetensors.torch import load_file


@torch.inference_mode()
def capture(source, dest):
    model, tok = open_model(source)
    anchor, p = questions()
    layer = model.model.layers[0]
    stash = []
    hook = layer.mlp.register_forward_pre_hook(
        lambda m, a: stash.append(a[0].float().cpu())
    )
    d = {}
    try:
        for k, ls in [("anchors", anchor), ("probes", [v[0] for v in p])]:
            ids = [tok.encode(s, add_special_tokens=False).ids for s in ls]
            n = max(map(len, ids))
            rows = torch.tensor([s + [0] * (n - len(s)) for s in ids], device="cuda")
            out = observe(model, model.model.embed_tokens(rows))
            lens = torch.tensor([len(s) for s in ids])
            ix = (
                torch.arange(n)[None, :] < lens[:, None]
                if k == "anchors"
                else (torch.arange(len(ids)), lens - 1)
            )
            d[k] = stash.pop()[ix]
        for k, ref, N, start in [
            ("negative", "calib", 4096, 0),
            ("english", "eval_en", 512, 84000),
        ]:
            ff = Path.home() / ("NeuronWorkshop/texts/" + ref + ".i32")
            samples = np.fromfile(ff, dtype="<i4", count=N, offset=start)
            for f in (
                torch.tensor(samples.astype("int64"), device="cuda")
                .view(-1, 64)
                .split(8)
            ):
                model.model(inputs_embeds=model.model.embed_tokens(f), use_cache=False)
            d[k] = torch.cat(stash)
            stash.clear()
    finally:
        hook.remove()
    d["negative"] = d["negative"].flatten(0, 1)
    d["text"] = torch.cat([d.pop("probes"), d.pop("english")[:, :-1].flatten(0, 1)])
    d["alpha"] = layer.lambda_2.float().cpu() * (0.05 / 0.0177)
    d.update({k: v.cpu() for k, v in layer.mlp.state_dict().items()})
    if Path(dest).exists():
        raise FileExistsError(dest)
    save_file(d, dest)
    print("layer 0", d["text"].shape)


if __name__ == "__main__":
    capture(*sys.argv[1:])
