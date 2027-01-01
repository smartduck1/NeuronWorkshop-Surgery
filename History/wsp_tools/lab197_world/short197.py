"""Generalization check on duration-excluded clips. The acoustic experiment already used these clips for evaluation only."""

from load197 import *
import capture197


@torch.no_grad()
def score_short(m, dest):
    meta = read(WORLD / "drops/source.json")
    source = read(WORLD / "revised/short.json")["ids"]
    need(not set(source) & set(meta["keys"]), "overlapping ids")
    samples = []
    for entry in capture197.index():
        if entry[0] not in source:
            continue
        key, x, w = capture197.convert(entry, frames=20, samples=11200)
        need(x is not None, "unexpected short clip")
        samples.append((key, x))
    need([k for k, x in samples] == source, "unmatched id")
    values = torch.tensor(np.stack([x for k, x in samples]), device="cuda")
    frames = values[:, :11]
    preds = {}
    for mode in ["future", "transport", "revision"]:
        preds[mode] = torch.cat(
            [m.imagine_drop(part, mode) for part in frames.split(12)]
        )
    preds["copy"] = frames[:, -1:].float() / 255
    preds["average"] = (preds["future"] + preds["transport"]) * 0.5
    preds["still"] = torch.cat(
        [m.imagine_drop(part[:, -1:].expand_as(part)) for part in frames.split(12)]
    )
    truth = values[:, [12, 15, 18]].float() / 255.0
    changed = (truth - preds["copy"]).abs().mean(-1) > 10 / 255.0
    motion = (truth - values[:, [13, 16, 19]].float() / 255.0).abs().mean(
        -1
    ) > 10 / 255.0
    mask = (
        changed
        & motion
        & ((frames[:, -1:].float() - frames[:, -2:-1].float()).abs().mean(-1) <= 10)
    )
    rows = {}
    metrics = {}
    for key, pred in preds.items():
        d = (pred - truth).abs().mean(-1) * 255.0
        rows[key] = d.flatten(1).mean(-1).tolist()
        metrics[key] = dict(
            mae=float(d.mean()),
            moving=float(d[changed].mean()),
            fresh=float(d[mask].mean()),
        )
    write(
        dest,
        dict(model=m.digest, n=len(source), keys=source, each=rows, metrics=metrics),
    )
    log("duration holdout", len(source), metrics)


if __name__ == "__main__":
    score_short(load_world(), Path(sys.argv[1]))
