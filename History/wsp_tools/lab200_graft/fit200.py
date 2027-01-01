"""Calibrate on the training split. Only ordinary gate, up and down projections survive."""

from splice200 import *
from probe200 import labels, decoder
import argparse


def cached(name, i):
    with safe_open(LAB200 / "fresh" / (name + ".safetensors"), framework="pt") as f:
        return f.get_tensor(f"b{i}v0").cuda().float()


def activations(mlp, h):
    x = h[:320].half()
    old = (
        mlp.act_fn(mlp.gate_proj(x) * (mlp.suv_gate * mlp.suv_scale))
        * mlp.up_proj(x)
        * (mlp.suv_up * mlp.suv_scale)
    )
    return mlp.down_proj(old).float().norm(dim=1).median()


def read_source(name, width, random):
    key = {
        "eye": "vision.encoder.layers.22.mlp.",
        "ear": "sense.whisper.model.encoder.layers.3.",
    }[name]
    with safe_open(PARENT200 / "model.safetensors", framework="pt") as f:
        a, b = [
            f.get_tensor(key + k + ".weight").cuda().float() for k in ("fc1", "fc2")
        ]
    idx = torch.randperm(
        len(a),
        device="cuda",
        generator=torch.Generator(device="cuda").manual_seed(len(a)),
    )[:width]
    a, b = a[idx], b[:, idx]
    if random:
        a = F.normalize(torch.randn_like(a)) * a.norm(dim=1, keepdim=True)
        b = F.normalize(torch.randn_like(b), dim=0) * b.norm(dim=0, keepdim=True)
    return a, b, idx


def collect(h, t):
    x = torch.cat([h, t])
    p = torch.cat([h.new_ones(len(h)), t.new_zeros(len(t))])
    sep = decoder(
        x * (0.18 + 0.82 * p[:, None]), torch.stack([p, 0.18 * (1 - p)], 1), 0.008
    )
    return sep[:, 0:1], sep[:, 1:2]


def fit_input(m, d, state, meta, args):
    layer = m.model.layers[1]
    f = layer.mlp
    h, v, t = [cached(k, 1) for k in ("train", "dev", "controls")]
    scale = activations(f, h)
    y, truth = [labels(d, k) for k in ("train", "dev")]
    X = d["train_x"].cuda()
    bias, off = collect(h, t)
    rate = (layer.lambda_2 * layer.lambda_scale).abs().float()
    axes = torch.randn(2560, 22, device="cuda") * rate.clamp(max=0.90)[:, None].square()
    basis = torch.linalg.qr(axes).Q
    log(
        "native scale",
        float(scale),
        "gain",
        float((basis * rate[:, None]).norm(dim=0).mean()),
    )
    parts = []
    index = {}
    for name, start, end, c0, c1, n in [
        ("eye", 0, 1024, 2, 12, args.eye),
        ("eye", 1024, 2048, 12, 22, args.eye),
        ("ear", 2048, 2432, 0, 2, args.ear),
    ]:
        a, b, idx = read_source(name, n, args.random)
        index[name] = idx.cpu()
        # Change coordinates from donor to host, conjugating both halves of the original MLP.
        P = decoder(h, X[:, start:end], 0.08)
        gate = P @ a.T
        z = h @ gate
        gate = (gate - bias * z.mean(0)) / z.std(0).clamp_min(1e-5)
        gate = 1.702 * gate + 4 * bias - 42 * off
        up = (bias - 0.05 * off).expand(-1, n).contiguous()
        g = h.half() @ gate.half()
        fires = (F.silu(g) * (h.half() @ up.half())).float()
        feats = fires @ b.T
        factor = feats.norm(dim=1).mean()
        target = y[:, c0:c1] - 1 / (c1 - c0)
        Q = decoder(feats / factor, target, args.readreg) / factor
        back = b.T @ Q
        va = (F.silu(v.half() @ gate.half()) * (v.half() @ up.half())).float() @ back
        tr = fires @ back
        ctrl = t.half() @ gate.half()
        log(
            "donor",
            start,
            "train,dev",
            rank(tr, target),
            rank(va, truth[:, c0:c1]),
            "dev amplitude",
            float(va.norm(dim=1).median()),
            "max ordinary gate",
            float(ctrl.max()),
        )
        down = (basis[:, c0:c1] @ back.T) * (
            args.strength * scale / tr.norm(dim=1).median()
        )
        parts.append((gate.T, up.T, down))
    n = args.eye * 2 + args.ear
    suv = h.new_ones(n) / f.suv_scale
    put(
        state,
        1,
        [torch.cat([p[j] for p in parts], int(j == 2)) for j in range(3)] + [suv, suv],
    )
    meta["blocks"]["1"] = dict(
        vision_width=args.eye,
        audio_width=args.ear,
        source="norm-matched Gaussian"
        if args.random
        else "vision.encoder.layers.22.mlp and sense.whisper.model.encoder.layers.3, paired fc1 rows and fc2 columns",
        gain=args.strength,
    )
    return index


def rewrite(m, i, state, meta, h, v, t, gate, up, down=None):
    """Rewire a few native cells. Original gate and up weights enter the solution as priors."""
    mlp = m.model.layers[i].mlp
    n = gate.shape[1]
    x = t.half()
    g = mlp.gate_proj(x) * (mlp.suv_gate * mlp.suv_scale)
    u = mlp.up_proj(x) * (mlp.suv_up * mlp.suv_scale)
    impact = (mlp.act_fn(g) * u).float().square().mean(
        0
    ).sqrt() * mlp.down_proj.weight.float().norm(dim=0)
    idx = impact.topk(n, largest=False).indices
    oldg, oldu, oldd, sg, su = refs(mlp)
    G = oldg[idx].T.float() * (sg[idx] * mlp.suv_scale).float()
    U = oldu[idx].T.float() * (su[idx] * mlp.suv_scale).float()
    B = oldd[:, idx].float()
    # Ridge updates on existing neurons, retaining each native direction outside the fitted subspace.
    A = torch.cat([h, t])
    G = G + decoder(A, torch.cat([gate - h @ G, -48 - t @ G]), 0.08)
    U = U + decoder(h, up - h @ U, 0.16)
    if i != 3:
        # Hard-margin updates with no class labels. This scalar ends up in the ordinary SiLU gate.
        weights = G.mean(1)
        X = torch.cat([h, -t])
        chol = torch.linalg.cholesky(
            X.T @ X + torch.eye(X.shape[1], device=X.device) * 0.06
        )
        for _ in range(48):
            e = (28 - X @ weights).clamp_min(0)
            weights = weights + torch.cholesky_solve((X.T @ e)[:, None], chol)[:, 0]
        G = weights[:, None].expand(-1, n)
    S = h.new_ones(n) / mlp.suv_scale
    if down is not None:
        B = down
    put(state, i, [G.T, U.T, B, S, S], idx)
    log(
        "rewire",
        i,
        "indices",
        idx.cpu().tolist(),
        "max ordinary gate",
        round(float((t @ G).max()), 2),
        "dev gate",
        round(float((v @ G).max(1).values.median()), 2),
    )
    meta["blocks"][str(i)] = dict(
        original_indices=idx.cpu().tolist(),
        outgoing="original Dory columns" if down is None else "language directions",
    )
    return G, U


def cross(m, d, state, meta, ids, i, final=False):
    both = trace(m, torch.cat([d["train_x"], d["dev_x"]]), i)
    h, v = both[: len(d["train_x"])], both[len(d["train_x"]) :]
    t = cached("controls", i)
    y, truth = [labels(d, k) for k in ("train", "dev")]
    scale = activations(m.model.layers[i].mlp, h)
    if not final:
        gate = (y[:, :2] * 2 - 1).repeat_interleave(10, 1) * 10
        up = (y[:, 2:22] - 0.1) * scale * 0.7
        G, U = rewrite(m, i, state, meta, h, v, t, gate, up)
        z = (F.silu(v @ G) * (v @ U)).reshape(-1, 2, 10).sum(1)
        log(
            "cross",
            rank(z, truth[:, 22:]),
            "command",
            rank((v @ G)[:, ::10], truth[:, :2]),
            "photos",
            rank((v @ U)[:, :10], truth[:, 2:12]),
            rank((v @ U)[:, 10:], truth[:, 12:22]),
        )
    else:
        down = F.normalize(m.lm_head.weight[ids].float()).T if i >= 30 else None
        gate = torch.ones_like(y[:, 22:]) * 24
        up = (y[:, 22:] - 0.10) * scale * 0.35
        G, U = rewrite(m, i, state, meta, h, v, t, gate, up, down)
        log(
            "final binding",
            rank(v @ U, truth[:, 22:]),
            "minimum drive",
            float((v @ G).min()),
        )


def main(args, host=None):
    torch.manual_seed(20261214)
    out = Path(args.out)
    out.mkdir()
    state = {}
    meta = dict(
        parent=HASH200,
        blocks={},
        arguments=vars(args),
        stimuli=read(LAB200 / "paired/lock.json")["panel"],
    )
    d = dataset()
    m, tok = load_host(PARENT200) if host is None else host
    ids = word_ids(tok)
    log("host ready", ids)
    if getattr(args, "literal_gain", 0):
        from literal200 import literal, verify_rectangles

        index = literal(m, d, state, meta, args)
        if not args.random:
            meta["copied"] = verify_rectangles(state, index, meta)
    else:
        index = fit_input(m, d, state, meta, args)
    save_file(index, out / "lineage.safetensors")
    journal = operate(m, state, [1])
    cross(m, d, state, meta, ids, 3)
    journal.update(operate(m, state, [3]))
    for i in (7, 33, 34):
        cross(m, d, state, meta, ids, i, True)
        journal.update(operate(m, state, [i]))
    pred = respond(m, d["dev_x"])
    meta["dev"] = score(pred, ids, d, "dev")
    log("dev", meta["dev"], [tok.decode([j]) for j in pred[:12].tolist()])
    save_file(state, out / "weights.safetensors")
    meta["weights"] = sha(out / "weights.safetensors")
    meta["lineage"] = sha(out / "lineage.safetensors")
    write(out / "surgery.json", meta)
    restore(m, journal)
    return state


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--eye", type=int, default=2048)
    p.add_argument("--ear", type=int, default=1024)
    p.add_argument("--random", action="store_true")
    p.add_argument("--strength", type=float, default=4.0)
    p.add_argument("--literal-gain", type=float, default=0.0)
    p.add_argument("--readreg", type=float, default=0.14)
    main(p.parse_args())
