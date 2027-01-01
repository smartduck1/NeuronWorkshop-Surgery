"""Cold reload, equality with all saved predictions and branch-level retention checks."""

from load197 import *
from fit_fall197 import dataset, targets
from plan197 import cases
from live197 import stream
from safetensors.torch import load_file
from test_fall197 import stats, summarize


def inspect_audio(w, y):
    pred = w.view(len(y), 20, 320).square().mean(-1)
    return float((pred.argmax(-1) - y.argmax(-1)).abs().float().mean() * 20)


@torch.no_grad()
def verify(m, out):
    b = m.model.layers[19]
    results = {}
    v, a, z, keys = dataset()
    x = v[z == 2, :11]
    v = v[z == 2]
    a = a[z == 2]
    truth = targets(v, a)
    if hasattr(b, "revision"):
        from fit_revision197 import batch_context, infer

        c = batch_context(b.mlp, b.soundfall, b.temporal, x)
        proposals = []
        for name, branch in [
            ("frames", "future"),
            ("forecast_rgb", "transport"),
            ("corrected", "revision"),
        ]:
            ref = load_file(WORLD / name / "predictions.safetensors", device="cuda")[
                "predicted"
            ]
            output = torch.cat([m.imagine_drop(i, branch) for i in v[:, :11].split(12)])
            drift = (ref - output).abs()
            log(
                "API batch 12",
                branch,
                "max",
                float(drift.max()),
                "mean",
                float(drift.mean()),
            )
            if branch != "revision":
                aligned = torch.cat(
                    [
                        getattr(b, branch)(
                            b.mlp, part, tuple(q[i * 24 : (i + 1) * 24] for q in c)
                        )
                        for i, part in enumerate(x.split(24))
                    ]
                )
                proposals.append(
                    torch.cat(
                        [
                            getattr(b, branch)(
                                b.mlp, x[i : i + 12], tuple(q[i : i + 12] for q in c)
                            )
                            for i in range(0, len(x), 12)
                        ]
                    )
                )
            else:
                aligned = torch.cat(
                    [
                        infer(b.revision, (x, *proposals, *c), ix)[0]
                        for ix in torch.arange(len(x), device="cuda").split(10)
                    ]
                )
            diff = float((ref - aligned).abs().max())
            log("original batch", branch, diff)
            need(diff < 0.0001, "RGB mismatch in original batch")
            need(
                float(drift.max()) * 255 < 1 and float(drift.mean()) * 255 < 0.01,
                "visible API drift",
            )
            results[branch] = dict(
                maximum=diff,
                clips=len(ref),
                api_max_delta=float(drift.max()),
                api_mean_delta=float(drift.mean()),
            )
            log(branch, results[branch])
    for tag, refine in [("anticipated", False), ("revised", True)]:
        stored = load_file(WORLD / tag / "outputs.safetensors", device="cuda")
        prediction = [m.anticipate(i, refine, audio=False) for i in v[:, :11].split(24)]
        values = [
            torch.cat([item[name] for item in prediction])
            for name in ["spectrum", "activity", "level"]
        ]
        difference = max(
            float((x - stored["frame11." + str(i)]).abs().max())
            for i, x in enumerate(values)
        )
        need(difference < 0.0001, "different drop forecast")
        wave = to_wave(values[0])
        results[tag] = dict(
            drift=difference, n=len(v), wave_peak_ms=inspect_audio(wave, truth[2])
        )
        log(tag, results[tag])
    # Intervene on the shared layer while leaving the learned branches fixed.
    from links196 import layer196

    replacement = layer196(18)

    def predict(x):
        return revise(b.soundfall(replacement, x), b.temporal(replacement, x))[:3]

    preds = tuple(
        torch.cat(items) for items in zip(*(predict(x) for x in v[:, :11].split(24)))
    )
    results["layer18"] = summarize(
        stats(preds, truth), torch.ones(len(v), device="cuda", dtype=torch.bool)
    )
    log("swapped", results["layer18"])
    for kind in KINDS:
        data = cases(Game(kind))
        rows = read(WORLD / f"scores/{kind}.json")["rows"]
        deep = {
            r["index"]: r["path"]
            for r in read(WORLD / "scores/deeper.json")["details"]
            if r["method"] == "beam"
        }
        count = 0
        for i, x in enumerate(data["held"]):
            expected = rows[i]["results"]["beam"]["path"]
            if kind == "cube" and i in deep:
                expected = deep[i]
            result = m.solve_board(kind, x, (12, 64) if kind == "cube" else (12,))
            need(expected == result["path"], "solver drift")
            count += expected is not None
        results[kind] = dict(loaded=len(rows), solved=count)
        log(kind, count)
    stream(
        b.mlp,
        b.forecast,
        sorted((WORLD / "follow").glob("*.ts")),
        out / "replay",
        m.forecast_control,
    )
    first = read(WORLD / "online/evaluation.json")
    second = read(out / "replay/evaluation.json")
    need(first == second, "live replay drift")
    results["activity"] = first["n"]
    from rescue197 import panel, utter

    xs, _ = panel(m, "new")
    samples = read(WORLD / "compact/new.json")
    answers = 0
    for r in samples:
        base = utter(m, r["question"], xs[r["task"]])
        need(base == r["baseline"], "inherited behavior drift")
        answers += len(base)
    results["unchanged_answers"] = answers
    write(out / "verified.json", dict(checkpoint=m.digest, results=results))
    log("verified", m.digest, answers)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    folder.mkdir()
    m = load_world()
    log("loaded", m.digest)
    verify(m, folder)
    if hasattr(m.model.layers[19], "revision"):
        from short197 import score_short

        score_short(m, folder / "duration.json")
    if len(sys.argv) > 2:
        from select197 import attempt

        attempt(m, Path(sys.argv[2]))
