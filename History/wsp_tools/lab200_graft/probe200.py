"""Measure modality survival, layer separation and loss of left-right binding without test data."""

from capture200 import *


def labels(d, name):
    side = d[name + "_side"].cuda()
    pair = d[name + "_y"].cuda()
    return torch.cat(
        [
            F.one_hot(side, 2),
            F.one_hot(pair, 10).flatten(1),
            F.one_hot(d[name + "_target"].cuda(), 10),
        ],
        1,
    ).float()


def decoder(h, y, reg):
    return torch.linalg.solve(
        h.T @ h + torch.eye(h.shape[1], device=h.device) * reg, h.T @ y
    )


def table():
    d = dataset()
    with (
        safe_open(LAB200 / "fresh/controls.safetensors", framework="pt") as c,
        safe_open(LAB200 / "fresh/train.safetensors", framework="pt") as a,
        safe_open(LAB200 / "fresh/dev.safetensors", framework="pt") as b,
    ):
        for k in (
            ["source"]
            + [f"b{i}v{j}" for i in LAYERS for j in range(2 if 8 <= i <= 27 else 1)]
            + ["out"]
        ):
            if k == "source":
                x = F.normalize(d["train_x"].cuda())
                v = F.normalize(d["dev_x"].cuda())
                txt = torch.zeros(16, 2560, device="cuda")
            else:
                x, v, txt = [z.get_tensor(k).float().cuda() for z in (a, b, c)]
            yield k, x, v, txt


def probe(out):
    d = dataset()
    result = []
    targets = labels(d, "train")
    truth = labels(d, "dev")
    for k, x, v, txt in table():
        inp = torch.cat([x, txt[::2]])
        y = torch.cat([targets, targets.new_zeros(len(txt[::2]), 32)])
        y = torch.cat([y, (2 * y[:, :2].sum(1) - 1)[:, None]], 1)
        w = decoder(inp, y, 0.12)
        z = v @ w
        cuts = [(0, 2), (2, 12), (12, 22), (22, 32)]
        acc = [
            round(
                float((z[:, a:b].argmax(1) == truth[:, a:b].argmax(1)).float().mean()),
                3,
            )
            for a, b in cuts
        ]
        selected = torch.stack([z[:, 2:12], z[:, 12:22]], 1)[
            torch.arange(len(z)), z[:, :2].argmax(1)
        ]
        acc.append(
            round(
                float((selected.argmax(1) == truth[:, 22:].argmax(1)).float().mean()), 3
            )
        )
        margin = [
            round(float(z[:, -1].min()), 3),
            round(float((txt[1::2] @ w[:, -1]).max()), 3),
        ]
        log(k, acc, margin)
        result.append(dict(layer=k, accuracy=acc, separation=margin))
    write(out, result)


if __name__ == "__main__":
    probe(Path(sys.argv[1]))
