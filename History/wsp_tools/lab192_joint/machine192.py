"""Torch tensor plan for the fused model. No ONNX import, external synthesis session, table of words or recorded audio."""

from common192 import *
import torch
import torch.nn.functional as F
import numpy as np
import math


def op(name, a, x):
    t = x[0] if len(x) else None
    u = x[1] if len(x) > 1 else None
    b = x[2] if len(x) > 2 else None
    axis = a.get("axis", 0)
    if name == "Gather":
        idx = [slice(None)] * t.ndim
        idx[axis] = u.long()
        return t[tuple(idx)]
    if name == "Transpose":
        return t.permute(a["perm"])
    if name == "Shape":
        return torch.tensor(t.shape, dtype=torch.long)[a.get("start", 0) : a.get("end")]
    if name == "Unsqueeze":
        for i in sorted(int(v) % (t.ndim + u.numel()) for v in u.flatten()):
            t = t.unsqueeze(i)
        return t
    if name == "Squeeze":
        if u is None:
            return t.squeeze()
        return t.squeeze(tuple(u.flatten().tolist()))
    if name == "Reshape":
        return t.reshape(
            tuple(
                v if v or a.get("allowzero", 0) else t.shape[i]
                for i, v in enumerate(u.flatten().tolist())
            )
        )
    if name == "Concat":
        return torch.cat(x, axis)
    if name == "ConstantOfShape":
        return torch.full(
            tuple(t.long().flatten().tolist()),
            a["fill"],
            dtype=getattr(torch, a["dtype"]),
        )
    if name == "Slice":
        axes = (
            x[3].flatten().tolist()
            if len(x) > 3 and x[3] is not None
            else list(range(u.numel()))
        )
        steps = (
            x[4].flatten().tolist()
            if len(x) > 4 and x[4] is not None
            else [1] * len(axes)
        )
        for k, start, end, step in zip(
            axes, u.flatten().tolist(), b.flatten().tolist(), steps
        ):
            sl = slice(start, end, step)
            if step < 0:
                t = torch.index_select(
                    t, k, torch.arange(*sl.indices(t.shape[k]), device=t.device)
                )
            else:
                ix = [slice(None)] * t.ndim
                ix[k] = sl
                t = t[tuple(ix)]
        return t
    if name == "Expand":
        return torch.broadcast_to(
            t, torch.broadcast_shapes(t.shape, tuple(u.flatten().tolist()))
        )
    if name == "Tile":
        return t.repeat(tuple(u.flatten().tolist()))
    if name == "Split":
        return torch.split(t, u.flatten().tolist(), dim=axis)
    if name == "Cast":
        return t.to(
            {1: torch.float32, 7: torch.int64, 9: torch.bool, 6: torch.int32}[a["to"]]
        )
    if name == "Pad":
        pads = u.view(2, -1).T.flip(0).flatten().tolist()
        while pads and pads[-2:] == [0, 0]:
            pads = pads[:-2]
        if not pads:
            return t
        if a.get("mode") == "edge":
            return F.pad(t, pads, "replicate")
        need(a.get("mode", "constant") == "constant", "unsupported mode")
        return F.pad(t, pads, "constant", 0 if b is None else b.item())
    if name == "Conv":
        need(not any(a["pads"]), "implicit pad unsupported")
        return F.conv1d(
            t,
            u,
            b,
            stride=a["strides"],
            dilation=a["dilations"],
            groups=a.get("group", 1),
        )
    if name == "LayerNormalization":
        need(axis == -1, "norm axes")
        return F.layer_norm(t, (t.shape[-1],), u, b, eps=a["epsilon"])
    if name == "BatchNormalization":
        return F.batch_norm(t, x[3], x[4], u, b, training=False, eps=a["epsilon"])
    if name == "ReduceSum":
        return torch.sum(
            t, dim=tuple(u.flatten().tolist()), keepdim=bool(a.get("keepdims", 1))
        )
    if name == "Gemm":
        return torch.addmm(
            b,
            t.T if a.get("transA") else t,
            u.T if a.get("transB") else u,
            alpha=a.get("alpha", 1.0),
            beta=a.get("beta", 1.0),
        )
    if name == "MatMul":
        return t @ u
    if name == "Add":
        return t + u
    if name == "Sub":
        return t - u
    if name == "Mul":
        return t * u
    if name == "Div":
        return (
            t / u
            if t.is_floating_point() or u.is_floating_point()
            else torch.div(t, u, rounding_mode="trunc")
        )
    if name == "Equal":
        return t == u
    if name == "BlockAttention":
        return torch.where(t, -torch.inf, u)
    if name == "Where":
        return torch.where(t, u, b)
    if name == "Pow":
        return t**u
    if name == "Reciprocal":
        return t.reciprocal()
    if name == "Clip":
        return torch.clamp(
            t, None if u is None else u.item(), None if b is None else b.item()
        )
    if name == "Relu":
        return F.relu(t)
    if name == "PRelu":
        return torch.where(t >= 0, t, t * u)
    if name == "Softmax":
        return F.softmax(t, dim=axis)
    if name == "Softplus":
        return F.softplus(t)
    if name == "Erf":
        return t.erf()
    if name == "Tanh":
        return t.tanh()
    if name == "Sin":
        return t.sin()
    if name == "Cos":
        return t.cos()
    if name == "Exp":
        return t.exp()
    raise ValueError("unknown operator " + name)


def execute(plan, weights, inputs, shared=None, trace=None):
    env = {k: weights[key] for k, key in plan["constant"].items()}
    env.update(inputs)
    for i, (kind, attr, src, dest) in enumerate(plan["steps"]):
        try:
            args = [env[k] if k else None for k in src]
            if kind == "Joint":
                need(shared is not None, "missing host")
                y = shared(attr, args)
            else:
                y = op(kind, attr, args)
            outputs = (y,) if isinstance(y, torch.Tensor) else y
            need(len(dest) == len(outputs), "output length")
            for k, v in zip(dest, outputs):
                env[k] = v
            if trace is not None and kind in ("Joint", "Conv", "LayerNormalization"):
                trace.append((plan["name"], i, kind, float(outputs[0].norm())))
            for name in plan["release"].get(str(i), []):
                env.pop(name, None)
        except Exception as e:
            raise RuntimeError(
                f"{plan['name']} operation {i} {kind} {src} {str(e)[:260]}"
            ) from e
    y = env[plan["result"]]
    need(torch.isfinite(y).all(), plan["name"] + " nonfinite output")
    return y


def release(steps, result):
    last = {
        x: str(i)
        for i, (_, _, src, _) in enumerate(steps)
        for x in src
        if x and x != result
    }
    ret = {}
    for x, i in last.items():
        ret.setdefault(i, []).append(x)
    return ret


def synth(
    plan,
    weights,
    chars,
    noise=None,
    voice=0,
    seed=192,
    steps=6,
    speed=1.0,
    shared=None,
    trace=None,
):
    need(
        4 <= steps <= 12 and 0 <= voice < 10 and 0.8 <= speed <= 1.25, "render settings"
    )

    def forward(k, **inputs):
        return execute(plan[k], weights, inputs, shared, trace)

    mask = torch.ones(1, 1, chars.shape[1])
    style = weights["speech.style"][voice : voice + 1]
    dur = (
        forward(
            "length",
            chars=chars[:, :, :64],
            text_mask=mask,
            style_dp=weights["speech.pace"][voice : voice + 1],
        ).item()
        / speed
    )
    need(0.08 < dur <= 30, "duration guard")
    samples = round(dur * 44100)
    n = math.ceil(samples / 3072)
    text = forward("text", chars=chars[:, :, 64:], text_mask=mask, style_ttl=style)
    x = (
        torch.from_numpy(
            np.random.default_rng(seed).standard_normal((1, 144, n)).astype("float32")
        )
        if noise is None
        else noise
    )
    energies = []
    for j in range(steps):
        x = forward(
            "flow",
            noisy_latent=x,
            text_emb=text,
            style_ttl=style,
            latent_mask=torch.ones(1, 1, n),
            text_mask=mask,
            current_step=torch.tensor([float(j)]),
            total_step=torch.tensor([float(steps)]),
        )
        rms = float(x.square().mean().sqrt())
        need(1e-4 < rms < 100, "latent collapse")
        energies.append(rms)
    wav = forward("wave", latent=x).flatten()[:samples]
    need(
        len(wav) == samples
        and 0.0001 < float(wav.square().mean().sqrt()) < 1
        and float(wav.abs().max()) < 5,
        "audio guard",
    )
    return wav, {"duration": dur, "energy": energies, "peak": float(wav.abs().max())}
