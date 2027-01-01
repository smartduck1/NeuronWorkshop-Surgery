"""Second study on the same families plus duration-excluded clips as an independent sample."""

from fit_echo197 import *
from test_fall197 import test, group, split
import capture197


@torch.no_grad()
def benchmark(dest):
    block = layer196()
    model = model_at(Fall, "soundfall")
    second = model_at(Temporal, "temporal")

    def forecast(shared, x):
        return revise(model(shared, x), second(shared, x))[:3]

    test(block, forecast, dest)
    write(
        dest / "revision.json",
        dict(
            models={
                k: sha(WORLD / k / "weights.safetensors")
                for k in ["temporal", "soundfall"]
            },
            code=sha(__file__),
            rule="Median peak bin from classifier, absolute error. Compare same observations and identical first frame with no motion. Reused family split. New duration split 400-700ms.",
        ),
    )
    v, a, z, keys = dataset()

    def score(x, w, train, bins):
        baseline = (
            train[:, 6400 : 6400 + 320 * bins]
            .reshape(len(train), bins, 320)
            .square()
            .mean(-1)
            .sqrt()
            .log()
        )
        base_peak = baseline.argmax(-1).median().expand(len(x))
        guesses = {"training_median_time": base_peak}
        for t in [6, 9, 11]:
            y = x[:, :t]
            for key, prefix in [
                ("frame" + str(t), y),
                ("last" + str(t), y[:, -1:].expand_as(y)),
                ("reverse" + str(t), y.flip(1)),
            ]:
                q = second(block, prefix)[1][:, :bins].softmax(1)
                guesses[key] = (q.cumsum(1) < 0.5).sum(-1)
        peak = (
            w[:, 6400 : 6400 + 320 * bins]
            .reshape(len(x), bins, 320)
            .square()
            .mean(-1)
            .argmax(-1)
        )
        return dict(
            n=len(x),
            truth=peak.tolist(),
            pred={k: v.tolist() for k, v in guesses.items()},
            mae_ms={
                k: float((val - peak).abs().float().mean() * 20)
                for k, val in guesses.items()
            },
        )

    main = score(v[z == 2, :11], a[z == 2], a[z == 0], 20)
    write(dest / "clock.json", main)
    log(main["mae_ms"])
    short = read(WORLD / "drops/source.json")["skipped"]
    clips = []
    for src in capture197.index():
        if src[0] not in short:
            continue
        key, x, w = capture197.convert(src, frames=11, samples=11200)
        if x is not None:
            clips.append((key, x, w))
    ids = [t[0] for t in clips]
    need(not set(keys) & set(ids), "clip overlap")
    out = score(
        torch.tensor(np.stack([t[1] for t in clips]), device="cuda"),
        torch.tensor(np.stack([t[2] for t in clips]), device="cuda"),
        a[z == 0],
        15,
    )
    out.update(ids=ids, unseen_families=sum(split(k) == 2 for k in ids))
    write(dest / "short.json", out)
    log("short clips", out["n"], out["mae_ms"])


if __name__ == "__main__":
    benchmark(Path(sys.argv[1]))
