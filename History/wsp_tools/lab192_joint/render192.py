"""Render live Dory text states to speech through actual tied host weights, using only the compiled checkpoint."""

from common192 import *
from states192 import ABC, formatted, char_ids, states, torch, np
from machine192 import synth
from scipy.io import wavfile
from safetensors import safe_open
from safetensors.torch import load_file
import time, argparse
import torch.nn.functional as F

MIX = {
    "early": [1, 0, 0, 0],
    "loops": [0, 0.5, 0.5, 0],
    "deep": [0, 0, 0, 1],
    "all": [0.5, 0.2, 0.2, 0.1],
    "blend": [0.8, 0.08, 0.08, 0.04],
}


def condition(states4, weights, mode):
    if mode == "fitted":
        return sum(
            z.float().cpu() @ weights["speech.cross." + str(i)]
            for i, z in enumerate(states4)
        )
    a = MIX[mode]
    return sum(
        (z.float().cpu() @ weights["speech.read." + str(i)]) * k
        for i, (z, k) in enumerate(zip(states4, a))
        if k
    )


class Tied:
    def __init__(self, host, intervention=None):
        self.host = host
        self.intervention = intervention
        self.calls = 0

    def __call__(self, attr, args):
        self.calls += 1
        j, n, up = attr["block"], attr["channels"], attr["up"]
        mlp = self.host.model.layers[j].mlp
        W = mlp.up_proj.weight[:n] if up else mlp.down_proj.weight[:, :n]
        x, T, bias = args
        v = x.transpose(1, 2).to(W.device)
        if self.intervention == j:
            W = W.roll(1, dims=0 if up else 1)
        if callable(self.intervention):
            W, bias = self.intervention(j, up, W, bias)
        if up:
            y = F.linear(F.linear(v, T), W.float())
        else:
            y = F.linear(F.linear(v, W.float()), T.T)
        return (y.cpu() + bias).transpose(1, 2).contiguous()


def attach(plan, w, device):
    for branch in plan.values():
        for kind, attr, src, _ in branch["steps"]:
            if kind == "Joint":
                key = branch["constant"][src[1]]
                w[key] = w[key].to(device)


def save_audio(dst, wave):
    a = wave.cpu().float().numpy()
    need(np.isfinite(a).all() and np.max(np.abs(a)) > 1e-6, "blank wave")
    with dst.open("xb") as h:
        wavfile.write(
            h,
            44100,
            (a / max(1.0, float(np.max(np.abs(a))) * 1.02) * 32767)
            .round()
            .astype("<i2"),
        )


def render(
    m,
    tok,
    plan,
    w,
    text,
    *,
    mode="blend",
    voice=0,
    steps=6,
    seed=192,
    speed=1.0,
    intervention=None,
):
    s = formatted(text)
    inputs = torch.tensor([char_ids(tok, s)], device=m.model.embed_tokens.weight.device)
    H = states(m, inputs)
    chars = condition(H, w, mode)
    joint = Tied(m, intervention)
    v, d = synth(
        plan, w, chars, voice=voice, steps=steps, seed=seed, speed=speed, shared=joint
    )
    d.update(
        operations=joint.calls,
        mode=mode,
        seed=seed,
        steps=steps,
        voice=voice,
        text=text,
    )
    return v, d


def prepare_host(path, fold):
    from melded import load

    m, t = load(path)
    meta = read(fold / "sharing.json")
    need(
        meta["parent"] == read(path / "experiment.json")["model"]
        and sha(fold / "joint.safetensors") == meta["weights"],
        "mismatched host",
    )
    w = load_file(fold / "joint.safetensors")
    plan = read(fold / "program.json")
    attach(plan, w, "cuda")
    return m, t, plan, w


def select(root, host, fold):
    root.mkdir()
    m, t, plan, w = prepare_host(host, fold)
    dev = [
        "A silver canoe crossed the quiet lake.",
        "Could you bring my coat before the train arrives?",
        "Three little dogs are sleeping by the stairs.",
        "They moved the garden bench into the shade.",
    ]
    rows = []
    teacher = load_file(Path("clean") / "train-only.safetensors")["target"]
    for i, text in enumerate(dev):
        sid = (0, 4, 6, 8)[i]
        s = formatted(text)
        z = states(m, torch.tensor([char_ids(t, s)], device="cuda"))
        for mode in [
            "teacher",
            "early",
            "all",
            "blend",
            "loops",
            "deep",
            "shuffle",
            "break",
        ]:
            start = time.monotonic()
            if mode == "teacher":
                chars = teacher[[ABC.index(ch) for ch in s]][None]
            else:
                chars = condition(
                    z, w, "blend" if mode in ("shuffle", "break") else mode
                )
                if mode == "shuffle":
                    chars[:, 4:-6] = chars[:, 4:-6].flip(1).clone()
            wired = Tied(m, 15 if mode == "break" else None)
            rec = dict(i=i, mode=mode, text=text, voice=sid)
            try:
                v, report = synth(plan, w, chars, voice=sid, seed=192 + i, shared=wired)
                fn = f"{i:02}-{mode}.wav"
                save_audio(root / fn, v)
                rec.update(report, file=fn, ops=wired.calls)
            except ValueError as exc:
                rec["error"] = str(exc)
            rows.append(rec)
            print(
                i,
                mode,
                round(time.monotonic() - start, 3),
                rec.get("error", "ok"),
                flush=True,
            )
        write(root / f"set-{i:02}.json", rows[-8:])
    write(root / "panel.json", rows)


if __name__ == "__main__":
    with torch.inference_mode():
        select(*(Path(x) for x in sys.argv[1:]))
