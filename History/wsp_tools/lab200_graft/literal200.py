"""Full rectangular submatrices copied from paired donor neurons. Only connections outside the rectangles are fitted."""

from fit200 import *

SLICES = [(0, 1024), (1024, 2048), (2048, 2432)]


def literal(m, d, state, meta, args):
    layer = m.model.layers[1]
    f = layer.mlp
    h, v, t = [cached(k, 1) for k in ("train", "dev", "controls")]
    scale = activations(f, h)
    y, truth = [labels(d, k) for k in ("train", "dev")]
    bias, off = collect(h, t)
    rate = (layer.lambda_2 * layer.lambda_scale).abs().float()
    axes = torch.randn(2560, 22, device="cuda") * rate.clamp(max=0.90)[:, None].square()
    index = {}
    parts = []
    for name, start, end, c0, c1, n in [
        ("eye", 0, 1024, 2, 12, args.eye),
        ("eye", 1024, 2048, 12, 22, args.eye),
        ("ear", 2048, 2432, 0, 2, args.ear),
    ]:
        a, b, idx = read_source(name, n, args.random)
        a, b = a.half().float(), b.half().float()
        index[name] = idx.cpu()
        A = h.new_zeros(2560, n)
        A[start:end] = a.T
        # Leave the donor input rectangle untouched. Use the other coordinates to compensate for the host mean only.
        rest = torch.cat([h[:, :start], h[:, end:]], 1)
        ones = decoder(rest, torch.ones_like(h[:, :1]), 0.003)
        c = torch.cat([ones[:start], ones.new_zeros(end - start, 1), ones[start:]])
        A = A - c @ (h @ A).mean(0, keepdim=True)
        gate = (8 * bias - 62 * off).expand(-1, n).contiguous()
        vmask = F.silu(v.half() @ gate.half()).float()
        raw = F.silu(h.half() @ gate.half()).float() * (h.half() @ A.half()).float()
        # Normalize over the fitted batch with one native gain per neuron. No sample-dependent controller.
        base = (raw @ b.T).norm(dim=1).median()
        gain = (scale * args.literal_gain / base).item()
        effective = float(
            (torch.tensor(gain / f.suv_scale).half() * f.suv_scale).item()
        )
        feats = (raw * effective) @ b.T
        factor = feats.norm(dim=1).mean()
        target = y[:, c0:c1] - 1 / (c1 - c0)
        Q = decoder(feats / factor, target, args.readreg) / factor
        va = (vmask * (v.half() @ A.half()).float() * effective) @ b.T @ Q
        tr = feats @ Q
        log(
            "literal",
            start,
            "train,dev",
            rank(tr, target),
            rank(va, truth[:, c0:c1]),
            "max ordinary gate",
            float((t @ gate[:, 0]).max()),
            "gain",
            effective,
        )
        q = axes[:, c0:c1].clone()
        q[start:end] = 0
        q = torch.linalg.qr(q).Q
        down = (q @ (Q.T @ b)) * (args.strength * scale / tr.norm(dim=1).median())
        down[start:end] = b
        parts.append(
            (
                gate.T,
                A.T,
                down,
                h.new_ones(n) / f.suv_scale,
                h.new_ones(n) * gain / f.suv_scale,
            )
        )
    put(state, 1, [torch.cat([p[j] for p in parts], int(j == 2)) for j in range(5)])
    meta["blocks"]["1"] = dict(
        vision_width=args.eye,
        audio_width=args.ear,
        source="random" if args.random else "paired literal fp16 rectangles",
        native_gain=args.literal_gain,
        additional_output_gain=args.strength,
    )
    return index


def verify_rectangles(state, lineage, meta):
    b = meta["blocks"]["1"]
    j = 0
    count = 0
    for name, (start, end) in zip(("eye", "eye", "ear"), SLICES):
        n = b["vision_width"] if name == "eye" else b["audio_width"]
        a, w, idx = read_source(name, n, False)
        need(torch.equal(idx.cpu(), lineage[name]), "neuron index mismatch")
        need(
            torch.equal(
                a.half().cpu(), state["1.up_proj.weight"][j : j + n, start:end]
            ),
            "input copy mismatch",
        )
        need(
            torch.equal(
                w.half().cpu(), state["1.down_proj.weight"][start:end, j : j + n]
            ),
            "output copy mismatch",
        )
        j += n
        count += 2 * n * (end - start)
    return count


def rectangle_cut(state, meta, key):
    out = {k: v.clone() for k, v in state.items()}
    b = meta["blocks"]["1"]
    j = 0
    for name, (start, end) in zip(("eye", "eye", "ear"), SLICES):
        n = b["vision_width"] if name == "eye" else b["audio_width"]
        if key in ("fc1", "both"):
            out["1.up_proj.weight"][j : j + n, start:end] = 0
        if key in ("fc2", "both"):
            out["1.down_proj.weight"][start:end, j : j + n] = 0
        if key == "fitted":
            col = out["1.down_proj.weight"][:, j : j + n]
            col[:start] = 0
            col[end:] = 0
        j += n
    return out
