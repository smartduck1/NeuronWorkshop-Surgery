"""Trace tied pathways, separate weight changes from hidden-state drift, and challenge a repair on untouched phrases."""

from joint192 import *
from render192 import Tied, states, condition, synth
from repair192 import links, compensate, orient
from end_to_end import text_states
from melded import unextend
from safetensors.torch import save_file
import torch.nn.functional as F


def distance(ref, y):
    spec = lambda x: (
        torch.stft(x, 1024, 256, window=torch.hann_window(1024), return_complex=True)
        .abs()
        .add(1)
        .log()
    )
    a = spec(ref)
    b = spec(y)
    l = min(a.shape[-1], b.shape[-1])
    err = float((a[:, :l] - b[:, :l]).norm() / a.norm())
    return dict(spectral=err, frames=len(y) - len(ref))


def lesions(which):
    def change(j, up, w, b):
        return (w.roll(17, 0), b) if up and j in which else (w, b)

    return change


@torch.inference_mode()
def scan(host, out):
    need(not out.exists(), "use new scan output")
    out.mkdir()
    m = load_joint(host)
    t = m.tokenizer
    plan = m.plan
    w = m.weights()
    rows = []
    text = "A silver canoe crossed the quiet lake."

    def channels(text):
        x = torch.tensor([char_ids(t, formatted(text))], device="cuda")
        return condition(states(m, x), w, "fitted")

    z = channels(text)

    def emit(z, weights, seed=192, action=None):
        return synth(plan, weights, z, shared=Tied(m, action), seed=seed)[0]

    ref = emit(z, w)
    save_audio(out / "baseline.wav", ref)
    for layer in range(1, 35):
        row = dict(mode="scan", layer=layer, text=text)
        try:
            y = emit(z, w, action=lesions([layer]))
            name = f"layer-{layer:02}.wav"
            save_audio(out / name, y)
            row.update(file=name, **distance(ref, y))
        except ValueError as ex:
            row.update(error=str(ex))
        rows.append(row)
        if layer % 5 == 0:
            print("scan", layer, row.get("spectral"), flush=True)
    write(out / "scan.json", rows)
    top = [
        r["layer"]
        for r in sorted(rows, key=lambda r: r.get("spectral", -1), reverse=True)
    ][:3]
    print("top on development", top, flush=True)
    # Apply an actual channel-order edit to the host up weights. Hold the incoming hidden states fixed first.
    new = dict(w)
    stats = []
    for branch, j, up, n, key in links(plan):
        if j in top and up:
            A = orient(m.model.layers[j].mlp.up_proj.weight, n, True)
            q, metric = compensate(A, A.roll(17, 0), w[key])
            new[key] = q
            stats.append(dict(branch=branch, layer=j, key=key, **metric))
    write(out / "recovery.json", stats)
    save_file(
        {k: new[k].cpu().contiguous() for k in w if w[k] is not new[k]},
        out / "repairs.safetensors",
        metadata={"host": m.digest},
    )
    phrases = [
        "The first balloon flew across the bay.",
        "Several candles lit the room after sunset.",
        "Bring a warm jacket for the walk home.",
    ]
    hs = [channels(text) for text in phrases]
    refs = [emit(v, w, seed=223 + i) for i, v in enumerate(hs)]
    backup = {j: m.model.layers[j].mlp.up_proj.weight.clone() for j in top}
    repairs = []
    # Make the in-memory host perturbation match a one-sided channel shift across nested 256, 1024 and 2048 row prefixes.
    # For heterogeneous widths use a single common permutation within the narrowest linked prefix.
    try:
        fixed = dict(w)
        details = []
        for j in top:
            widths = [n for _, k, up, n, _ in links(plan) if k == j and up]
            p = m.model.layers[j].mlp.up_proj.weight
            p[: min(widths)].copy_(backup[j][: min(widths)].roll(17, 0))
            for branch, k, up, n, key in links(plan):
                if j == k and up:
                    fixed[key], info = compensate(
                        orient(backup[j], n, True), orient(p, n, True), w[key]
                    )
                    details.append(dict(branch=branch, layer=j, key=key, **info))
        write(out / "live-recovery.json", details)
        for i, text in enumerate(phrases):
            changed = channels(text)
            for name, H, weights in [
                ("baseline", hs[i], w),
                ("broken", hs[i], w),
                ("repaired", hs[i], fixed),
                ("live_broken", changed, w),
                ("live_repaired", changed, fixed),
            ]:
                key = f"{i}-{name}.wav"
                row = dict(mode=name, text=text, i=i)
                try:
                    wave = (
                        refs[i]
                        if name == "baseline"
                        else emit(H, weights, seed=223 + i)
                    )
                    save_audio(out / key, wave)
                    row.update(file=key, **distance(refs[i], wave))
                except ValueError as ex:
                    row.update(error=str(ex))
                repairs.append(row)
        write(out / "panel.json", repairs)
    finally:
        for j, p in backup.items():
            m.model.layers[j].mlp.up_proj.weight.copy_(p)
    restored = emit(channels(phrases[0]), w, seed=223)
    proof = {
        "max_error_after_undo": float((restored - refs[0]).abs().max()),
        "model": m.digest,
    }
    x, target = text_states(m)
    unextend(m, -1)
    unextend(m)
    old, _ = text_states(m)
    proof.update(
        english_states=len(x),
        max_abs_hidden_delta=float((old - x).abs().max()),
        identical_states=int((old == x).all(1).sum()),
    )
    write(out / "undo.json", proof)
    print("restored", proof)


if __name__ == "__main__":
    scan(*(Path(k) for k in sys.argv[1:]))
