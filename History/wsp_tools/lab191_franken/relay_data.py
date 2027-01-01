"""Capture post-recurrence states for a second, independent experiment routing media into ordinary vocabulary."""

from melded import *
from record import questions, text
from safetensors.torch import save_file
import sys


@torch.inference_mode()
def get(root, folder, dest):
    require(not dest.exists(), "use a fresh file")
    model, tok = load(folder)
    ids = digit_ids(tok)
    bank = np.load(root / "bank.npz")
    ix = bank["spec"][:, 0] < 2
    spec = bank["spec"][ix]
    emb = wiring(model, tok, spec, bank["data"][ix])

    def run(z, index):
        records = observe(model, z)
        return torch.cat(
            [records[k][index].float() for k in ("residual", "h", "signal")], dim=-1
        )

    h = torch.cat([run(b, (slice(None), -1)) for b in emb.split(96)])
    data = dict(spec=torch.tensor(spec), media=h, ids=torch.tensor(ids))
    anchor, pairs = questions()

    def probe(phrases, allsteps=False):
        z = text(model, tok, phrases, allsteps)
        return torch.cat([z[k] for k in ("residual", "h", "signal")], -1)

    data["anchor"] = probe(anchor, True)
    data["probe"] = probe([k for k, v in pairs])
    data["probe_truth"] = torch.tensor(
        [tok.encode(v, add_special_tokens=False).ids[0] for k, v in pairs]
    )
    for kind, src, n, offset in [
        ("train", "calib", 8192, 0),
        ("valid", "eval_en", 2048, 24000),
        ("check", "eval_en", 4096, 100000),
    ]:
        path = Path.home() / f"NeuronWorkshop/texts/{src}.i32"
        token = torch.tensor(
            np.fromfile(path, dtype="<i4", count=n, offset=offset).astype("int64"),
            device="cuda",
        ).view(-1, 64)
        data[kind] = torch.cat(
            [
                run(model.model.embed_tokens(b), (slice(None), slice(None, -1)))
                for b in token.split(8)
            ]
        ).flatten(0, 1)
        data[kind + "_truth"] = token[:, 1:].flatten()
        print(kind, data[kind].shape, flush=True)
    for k in ["media", "train", "anchor", "probe", "valid", "check"]:
        data[k], data[k + "_h"], data[k + "_signal"] = data[k].chunk(3, dim=-1)
    last = model.model.layers[-1]
    data["alpha"] = (last.lambda_2 * last.lambda_scale).abs()
    head = model.lm_head
    data["scale"] = head.logit_scale[ids].float() * head.logit_scale_factor
    data["rows"] = head.weight[ids]
    for k in ["probe", "media", "valid", "check"]:

        def reduce(x):
            logits = head(x.half()).float()
            val = logits[:, ids].clone()
            logits[:, ids] = -torch.inf
            mx = logits.max(-1)
            return torch.cat(
                [
                    val,
                    mx.values[:, None],
                    mx.indices[:, None].float(),
                    torch.logsumexp(logits, -1)[:, None],
                ],
                1,
            )

        data[k + "_logits"] = torch.cat([reduce(x) for x in data[k].split(96)])
    save_file(
        {k: v.contiguous().cpu() for k, v in data.items()},
        dest,
        metadata={
            "model": json.loads((folder / "experiment.json").read_bytes())["model"]
        },
    )
    print(
        "scales",
        data["scale"].tolist(),
        "row norms",
        data["rows"].float().norm(dim=-1).tolist(),
    )


if __name__ == "__main__":
    get(*(Path(k) for k in sys.argv[1:]))
