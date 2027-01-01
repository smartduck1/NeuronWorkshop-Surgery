"""Test a 10-row vocabulary edit after both loops. Require actual top-1 across the entire vocabulary."""

from pathlib import Path
import json, sys
from safetensors import safe_open
from safetensors.torch import save_file
import torch
import torch.nn.functional as F


def run(source, out):
    if out.exists():
        raise FileExistsError(out)
    with safe_open(source, framework="pt") as f:
        d = {k: f.get_tensor(k) for k in f.keys()}
        digest = f.metadata()["model"]
    m, s, y, _ = d["spec"].T
    ids = d["ids"]
    rows = d["rows"].float()

    def scores(key, delta):
        p = d[key + "_logits"]
        logp = (
            p[:, :10]
            if delta is None
            else ((d[key].half() @ (rows + delta).half().T).float() * d["scale"])
        )
        idx = logp.max(-1)
        pred = torch.where(idx.values >= p[:, 10], ids[idx.indices], p[:, 11].long())
        return pred, logp

    def text(key, delta):
        base, orig = scores(key, None)
        changed, new = scores(key, delta)
        y = d[key + "_truth"]
        other = d[key + "_logits"][:, 12, None]
        a = F.log_softmax(torch.cat((orig, other), 1).double(), 1)
        b = F.log_softmax(torch.cat((new, other), 1).double(), 1)
        kl = (a.exp() * (a - b)).sum(1)
        return dict(
            n=len(y),
            lost=int(((base == y) & (changed != y)).sum()),
            flip=int((changed != base).sum()),
            maxkl=kl.max().item(),
            mean=kl.mean().item(),
        )

    def rec(delta, split):
        pred, _ = scores("media", delta)
        return [int(((pred == ids[y]) & (m == j) & (s == split)).sum()) for j in (0, 1)]

    ix = s == 0
    h = d["media"][ix]
    a = torch.cat([d["anchor"] * 4, d["train"]])
    g = h.T @ h
    guard = a.T @ a
    y0 = d["media_logits"][ix, :10]
    ceiling = d["media_logits"][ix, 10, None]
    truth = F.one_hot(y[ix], 10).float()
    summary = {"parent": digest, "base": rec(None, 1), "trials": []}
    top = None
    for protect in [0.2, 2.0, 10.0]:
        for ridge in [0.001, 0.01, 0.1, 0.5]:
            u = g + guard * protect
            u.diagonal().add_(ridge)
            dual = torch.cholesky_solve(h.T, torch.linalg.cholesky(u)).T
            for contrast in [4.0, 12.0, 22.0]:
                target = (ceiling + 5 - y0) + (truth - 0.1) * contrast
                for gain in [0.9, 1.1, 1.35]:
                    w = (target.T @ dual) / d["scale"][:, None] * gain
                    saved = (rows + w).bfloat16().float()
                    delta = saved - rows
                    val = rec(delta, 1)
                    lang = text("valid", delta)
                    probes = text("probe", delta)
                    size = float(delta.norm(dim=1).max())
                    reasons = []
                    if size > 2:
                        reasons.append("row norm")
                    if (
                        lang["lost"] + probes["lost"]
                        or max(lang["maxkl"], probes["maxkl"]) > 0.005
                    ):
                        reasons.append("language")
                    if val[0] < 60 or val[1] < 40:
                        reasons.append("recognition")
                    summary["trials"].append(
                        dict(
                            protect=protect,
                            ridge=ridge,
                            contrast=contrast,
                            gain=gain,
                            val=val,
                            lang=lang,
                            probe=probes,
                            norm=size,
                            blocked=reasons,
                        )
                    )
                    score = (sum(val), -size)
                    if not reasons and (not top or score > top[0]):
                        top = score, delta, len(summary["trials"]) - 1
    out.mkdir(parents=True)
    if top:
        delta = top[1]
        summary.update(winner=top[2], reserve=rec(delta, 2), check=text("check", delta))
        if not summary["check"]["lost"] and summary["check"]["maxkl"] <= 0.005:
            save_file(
                dict(weight=(rows + delta).bfloat16(), ids=ids),
                out / "candidate.safetensors",
                metadata={"parent": digest},
            )
    (out / "relay.json").write_text(json.dumps(summary, allow_nan=False, indent=1))
    print(
        "base",
        summary["base"],
        "selected",
        top and top[2],
        summary.get("reserve"),
        summary.get("check"),
    )
    for p in sorted(summary["trials"], key=lambda p: -sum(p["val"]))[:2]:
        print(p)


if __name__ == "__main__":
    run(*(Path(k) for k in sys.argv[1:]))
