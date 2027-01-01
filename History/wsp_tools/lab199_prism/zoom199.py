"""Causal intervention on the learned spatial attention weights. Uses the detached layer and fixed inputs."""

from fit199 import *
from collections import Counter
from safetensors.torch import load_file
from capture193 import COLORS


@torch.no_grad()
def test(out):
    out.mkdir()
    inner, table = assets()
    net = Optic().cuda().eval()
    net.load_state_dict(load_file(STUDY / "optic/weights.safetensors", device="cuda"))
    with safe_open(SOURCE / "model.safetensors", framework="pt") as f:
        pass
    # Record exact, in-model logits for offline interventions on attention energies.
    samples = read(STUDY / "checked/colors/cases.json")
    factors = [0.75, 1.0, 1.2, 1.5, 2.0, 2.5, 3.0]
    metrics = {}
    preds = {}
    for name, seed in [("diagnostic", 347771), ("new", 2321440)]:
        torch.manual_seed(seed)
        data = []
        expected = []
        slots = []
        notes = []
        for hard in [False, True]:
            for i in range(8 if name == "diagnostic" else 16):
                glyph, pos, size, t, slot = draw(table, 48, True)
                if hard:
                    size = (size * 1.25).clamp(0.7, 1.29)
                    pos = pos * 0.84 + torch.rand_like(pos) * 0.21 - 0.105
                z = inner.paint(glyph, pos, size)
                if hard:
                    z += torch.randn_like(z) * 0.075
                h = net.local(z - inner.background)
                bias = net.space * net.scale[None, :, None, None]
                scores = net.key(h)
                v = net.value(h).flatten(2).transpose(1, 2)
                cand = torch.stack(
                    [((scores + bias * f).flatten(2).softmax(-1) @ v) for f in factors],
                    2,
                )
                for j in range(5):
                    k, idx = torch.where(slot == j)
                    if name == "diagnostic":
                        old = samples[len(notes)]
                        need(
                            old["target"] == [COLORS[v] for v in t[k, idx].tolist()],
                            "label order drift",
                        )
                        mismatch = [
                            (o, COLORS[v])
                            for o, v in zip(
                                old["trial"], cand[k, j, 1].argmax(1).tolist()
                            )
                            if o != COLORS[v]
                        ]
                        if mismatch:
                            log("pre-unembedding mismatch", i, j, mismatch)
                    notes.append((j, len(k)))
                    data.append(cand[k, j])
                    expected.append(t[k, idx])
                    slots.append(torch.full_like(k, j))
        x = torch.cat(data)
        gold = torch.cat(expected)
        route = torch.cat(slots)
        correct = x.argmax(-1) == gold[:, None]
        results = []
        for i, f in enumerate(factors):
            row = dict(
                factor=f,
                misses=int((~correct[:, i]).sum()),
                wins=int((~correct[:, 1] & correct[:, i]).sum()),
                losses=int((correct[:, 1] & ~correct[:, i]).sum()),
                by_slot=[int((~correct[:, i] & (route == j)).sum()) for j in range(5)],
            )
            results.append(row)
            log(name, row)
        for key, v in [("scores", x), ("gold", gold), ("slot", route)]:
            preds[name + "_" + key] = v.cpu()
        metrics[name] = dict(n=len(gold), metrics=results)
    save_file(preds, out / "cache.safetensors")
    write(out / "measurements.json", metrics)


if __name__ == "__main__":
    test(Path(sys.argv[1]))
