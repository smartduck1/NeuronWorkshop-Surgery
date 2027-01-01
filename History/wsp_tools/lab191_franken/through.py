"""Teach the existing final FFN to express image and audio answers through the unchanged language head."""

import torch, sys, json
from pathlib import Path
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from surgery import unit, rounded, sphere, inverse, need
from freeze import sha


def fit(x, target, ridge):
    g = x.T @ x
    g.diagonal().add_(ridge)
    return torch.cholesky_solve(x.T @ target, torch.linalg.cholesky(g)).T


@torch.no_grad()
def route(source, model, out):
    need(not out.exists(), "choose a new branch")
    with safe_open(source, framework="pt") as f:
        parent = f.metadata()["model"]
    need(
        json.loads((model / "experiment.json").read_bytes())["model"] == parent,
        "parent mismatch",
    )
    d = load_file(source, device="cuda")
    ids = d["ids"]
    with safe_open(model / "model.safetensors", framework="pt") as f:
        base = {
            k[len("backbone.layers.71.mixer.") :]: f.get_tensor(k).cuda().half()
            for k in f.keys()
            if k.startswith("backbone.layers.71.mixer.")
        }
        head = f.get_tensor("lm_head.weight").cuda().half()
        scale = f.get_tensor("lm_head.logit_scale").cuda().float() * (1 / 0.0177)
    m, s, y, _ = d["spec"].T
    train = s == 0
    h = d["media_h"][train]
    neg = torch.cat([d["train_h"], d["anchor_h"]])
    # One media detector, two 10-way classifiers. Only one bank should be active.
    detect = torch.cat(
        (F.one_hot(m[train], 2).float() * 2 - 1, neg.new_full((len(neg), 2), -1))
    )
    gate = fit(torch.cat([h, neg]), detect, 0.1).repeat_interleave(10, dim=0)
    train_t = F.one_hot(y[train], 10).float()
    alpha = d["alpha"]
    direction = unit(d["rows"].float() * alpha.float())

    def mag(H):
        v = H.half()
        up = (v @ base["up_proj.weight"].T) * (base["suv_up"] * 2560**0.5)
        g = (v @ base["gate_proj.weight"].T) * (base["suv_gate"] * 2560**0.5)
        return (up * F.silu(g)).float().norm(dim=1, keepdim=True)

    factors = {}
    for key in ["probe", "valid", "media", "check"]:
        factors[key] = mag(d[key + "_h"])
        print(
            key,
            "gate(max) quantiles",
            torch.quantile(
                (d[key + "_h"] @ gate.T).max(1).values,
                torch.tensor([0.0, 0.01, 0.5, 0.99, 1.0], device="cuda"),
            ).tolist(),
            "norm",
            float(factors[key].mean()),
            flush=True,
        )

    def graft(ridge, sharp, volume, offset):
        classifiers = []
        for tag in range(2):
            ix = m[train] == tag
            classifiers.append((train_t[ix] + offset).T @ inverse(h[ix], None, ridge))
        up = torch.cat(classifiers)
        return {
            "gate_proj.weight": rounded(gate * sharp / 2560**0.5),
            "up_proj.weight": rounded(up / 2560**0.5),
            "suv_up": torch.ones(20, device="cuda", dtype=torch.float16),
            "suv_gate": torch.ones(20, device="cuda", dtype=torch.float16),
            "down_proj.weight": rounded(direction.T.repeat(1, 2) * volume / sharp),
        }

    def forward(k, w):
        x = d[k + "_h"].half()
        z = F.silu((x @ w["gate_proj.weight"].T) * 2560**0.5) * (
            (x @ w["up_proj.weight"].T) * 2560**0.5
        )
        signal = (
            d[k + "_signal"]
            + (z.float() @ w["down_proj.weight"].float().T) / factors[k]
        )
        return sphere(x + alpha * (sphere(signal) - x))

    def predict(k, w, ix):
        z = forward(k, w)[ix]
        return torch.cat(
            [(b @ head.T).float().mul_(scale).argmax(1) for b in z.split(128)]
        )

    def grades(w, split):
        inds = s == split
        good = predict("media", w, inds) == ids[y[inds]]
        return [int((good & (m[inds] == j)).sum()) for j in range(2)]

    log = []
    best = None
    for ridge in [0.002, 0.02, 0.1]:
        for sharp in [18, 30]:
            for vol in [2, 10, 40, 140, 480]:
                for offset in [0.0, -0.1, 0.08]:
                    w = graft(ridge, sharp, vol, offset)
                    val = grades(w, 1)
                    mov = [
                        float((forward(k, w).float() - d[k]).norm(dim=1).max())
                        for k in ("valid", "probe")
                    ]
                    norms = {
                        k: float(v.float().norm() / base[k].float().norm())
                        for k, v in w.items()
                    }
                    score = (sum(val), min(val), -max(norms.values()))
                    ok = (
                        max(mov) <= 0.003
                        and max(norms.values()) <= 5
                        and val[0] >= 60
                        and val[1] >= 40
                    )
                    log.append(
                        dict(
                            ridge=ridge,
                            sharp=sharp,
                            volume=vol,
                            offset=offset,
                            val=val,
                            movement=mov,
                            norms=norms,
                            eligible=ok,
                        )
                    )
                    if ok and (best is None or best[0] < score):
                        best = (score, len(log) - 1, w)
        print("best", max(log, key=lambda p: sum(p["val"])), flush=True)
    out.mkdir()
    report = dict(parent=parent, data=sha(source), trials=log)
    if best:
        _, i, w = best
        report.update(
            winner=i,
            reserve=grades(w, 2),
            check_movement=float(
                (forward("check", w).float() - d["check"]).norm(dim=1).max()
            ),
        )
        print(
            "choice", i, log[i], report["reserve"], report["check_movement"], flush=True
        )
        if report["check_movement"] <= 0.003:
            save_file(
                {k: v.contiguous().cpu() for k, v in w.items()},
                out / "last.safetensors",
                metadata={"parent": parent},
            )
            report["last"] = sha(out / "last.safetensors")
    (out / "through.json").write_text(json.dumps(report, indent=1, allow_nan=False))


if __name__ == "__main__":
    route(*(Path(k) for k in sys.argv[1:]))
