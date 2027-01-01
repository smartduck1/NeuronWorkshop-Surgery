"""Pack both final matrices at four bits and bake a fitted low-rank correction when loading them."""

import torch
from deep_data import arguments
from deep_fit import restore_delta, save
from joint_fit import IN, OUT, constrain
from pair_scan import after
from pair_trace import direct, material, patch
from study import file_hash, read, store
from verdict import check


def four(x):
    check(
        x.ndim == 2
        and x.shape[1] % 2 == 0
        and x.isfinite().all()
        and x.dtype == torch.float32,
        "Expected finite even-width float32 matrix",
    )
    step = x.abs().amax(1, keepdim=True) / 7
    q = (x / step.clamp(min=1.0e-30)).round().clamp(-7, 7).to(torch.int16) + 7
    return (q[:, ::2] | (q[:, 1::2] << 4)).to(torch.uint8), step


def unpack(data, step):
    check(
        data.ndim == 2
        and data.dtype == torch.uint8
        and step.dtype == torch.float32
        and step.shape == (data.shape[0], 1)
        and step.isfinite().all()
        and (step >= 0).all(),
        "Invalid packing metadata",
    )
    q = torch.stack([data & 15, data >> 4], dim=2).flatten(1)
    check((q <= 14).all(), "Bad packed value")
    return (q.float() - 7) * step


def compress(w, correction, rank=3):
    check(
        1 <= rank <= min(correction.shape) and w["wo"].shape == correction.shape,
        "Correction shape",
    )
    # The centered four-topic head leaves three independent score differences.
    u, s, v = torch.linalg.svd(correction.double(), full_matrices=False)
    result = {"left": (u[:, :rank] * s[:rank]).float(), "right": v[:rank].float()}
    for k in ("wi", "wo"):
        raw, scale = four(w[k])
        result[k] = raw
        result[k + "_scale"] = scale
    return result


def decode(data):
    wi = unpack(data["wi"], data["wi_scale"])
    wo = unpack(data["wo"], data["wo_scale"])
    fix = data["left"] @ data["right"]
    check(
        fix.shape == wo.shape and wi.T.shape == wo.shape and fix.isfinite().all(),
        "Unexpected tensor dimensions",
    )
    return {IN: wi, OUT: wo + fix}


def run(a):
    f = a.folder
    p = f / "transform"
    plan = read(p / "cycle-policy.json")
    x, h, goal = [], [], []
    hold = {}
    for k, indices in plan["guard"].items():
        d, w, _ = material(f, k)
        x.append(d["x"][indices])
        h.append(d["h"][indices])
        votes = read(p / f"cycle-after-{k}.json")["votes"]
        goal.extend(votes[i] for i in indices)
    x, h, t = torch.cat(x), torch.cat(h), torch.tensor(goal)
    for stage in ("joint", "pair", "cycle"):
        w = after(w, patch(f, stage))
    q = {**w, **{k: unpack(*four(w[k])) for k in ("wi", "wo")}}
    raw = direct({"x": x, "h": h}, w, q["wi"], q["wo"]).argmax(1)
    broken = (raw != t).nonzero().flatten().tolist()
    check(
        broken == read(p / "cycle-precision.json")["formats"]["int4"]["raw"]["broken"],
        "Different rounding",
    )
    patch4, _, history = constrain(
        x, h, t, len(t), q, torch.zeros_like(q["wi"]), torch.zeros_like(q["wo"]), []
    )
    entry = save(f, "cycle-pack4", compress(w, patch4[OUT]))
    data = restore_delta(f, entry)
    new = decode(data)
    restored = direct({"x": x, "h": h}, w, new[IN], new[OUT]).argmax(1)
    check(torch.equal(t, restored), "Restored checkpoint violates constraints")
    for k in plan["holdout"]:
        d, _, _ = material(f, k)
        hold[k] = direct(d, w, new[IN], new[OUT]).argmax(1).tolist()
    info = {
        "policy": file_hash(p / "cycle-policy.json"),
        "weights": entry,
        "history": history,
        "broken": len(broken),
        "rank": data["left"].shape[1],
        "packed": (f / entry["file"]).stat().st_size,
        "raw": sum(w[k].numel() * 4 for k in ("wi", "wo")),
        "guards": restored.tolist(),
        "views": hold,
    }
    store(p / "cycle-bridge.json", info)
    print(
        "Verified after reload",
        info["packed"],
        "bytes for two matrices",
        len(restored),
        "protected",
        flush=True,
    )


if __name__ == "__main__":
    run(arguments(__doc__))
