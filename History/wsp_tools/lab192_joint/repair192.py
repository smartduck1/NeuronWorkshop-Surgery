"""Locate and repair drift in tied linear operators after a host edit. Preserve the new host and adjust only the complementary speech factors."""

from common192 import *
import torch
from safetensors.torch import save_file, load_file
from safetensors import safe_open


def links(plan):
    for name, section in plan.items():
        for kind, attr, inputs, _ in section["steps"]:
            if kind == "Joint":
                yield (
                    name,
                    attr["block"],
                    attr["up"],
                    attr["channels"],
                    section["constant"][inputs[1]],
                )


def orient(W, n, up):
    return (W[:n] if up else W[:, :n].T).contiguous().float()


def compensate(before, after, partner, limit=4.0, epsilon=1e-5):
    """Minimum-change repair in the measured response, including conversion back to storage precision."""
    need(
        before.ndim == after.ndim == partner.ndim == 2
        and before.shape == after.shape
        and before.shape[1] == partner.shape[0],
        "different coordinates",
    )
    need(0 < epsilon < 0.01 and 0 < limit <= 10, "invalid bounds")
    a, b, c = before.float(), after.float(), partner.float()
    need(all(torch.isfinite(t).all() for t in [a, b, c]), "bad weights")
    target = a @ c
    norm = target.norm()
    need(norm > 1e-6, "zero original response")

    def deviation(d):
        return float((b @ d.float() - target).norm() / norm)

    prior = deviation(c)
    result = partner
    if prior > epsilon:
        factor, info = torch.linalg.cholesky_ex(b @ b.T)
        need(int(info) == 0, "changed projection lost row rank")
        for _ in range(3):
            error = target - b @ result.float()
            update = b.T @ torch.cholesky_solve(error, factor)
            result = (result.float() + update).to(partner.dtype)
    post = deviation(result)
    size = float((result.float() - c).norm() / c.norm())
    need(post <= epsilon and size <= limit, "repair out of bounds")
    return result, dict(before=prior, after=post, change=size)


def proposal(joint, edited, out):
    """Write a candidate patch only. Target is an edited copy with the original raw Dory key layout."""
    need(not out.exists(), "choose fresh output")
    old = joint / "model.safetensors"
    need(sha(old) == read(joint / "experiment.json")["model"], "bad base")
    digest = sha(edited)
    items = []
    stash = {}
    with (
        safe_open(old, framework="pt") as base,
        safe_open(edited, framework="pt") as new,
    ):
        plan = json.loads(base.metadata()["graph"])
        need(
            {k for k in base.keys() if not k.startswith("speech.")}
            == {k for k in new.keys() if not k.startswith("speech.")},
            "incompatible host",
        )
        for name, j, up, n, key in links(plan):
            proj = "up" if up else "down"
            raw = f"backbone.layers.{2 * j + 1}.mixer.{proj}_proj.weight"
            a = base.get_tensor(raw)
            b = new.get_tensor(raw)
            need(
                a.shape == b.shape and a.dtype == b.dtype, "changed shape or precision"
            )
            if torch.equal(a, b):
                continue
            p, stat = compensate(
                orient(a, n, up), orient(b, n, up), base.get_tensor(key)
            )
            items.append(dict(group=name, layer=j, weight=raw, factor=key, **stat))
            if stat["change"]:
                stash[key] = p.contiguous().clone()
    need(sha(edited) == digest, "changed during repair")
    out.mkdir()
    if stash:
        save_file(stash, out / "repaired.safetensors", metadata={"parent": digest})
    write(out / "receipt.json", dict(parent=digest, changed=items, release=False))
    print(
        len(stash),
        "factor corrections proposed. Recheck language states and speech before use.",
    )


if __name__ == "__main__":
    proposal(*(Path(x) for x in sys.argv[1:]))
