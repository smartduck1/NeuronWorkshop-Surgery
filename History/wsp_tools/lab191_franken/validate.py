"""Sealed split, blinded forward passes, controls and in-memory exact undo. Run on CUDA."""

from melded import *
from surgery import report, compact
from record import text, questions
from wide import setup
from teacher import features
import sys
from torch.nn.functional import log_softmax


def roundtrip(model, tok, spec, out):
    batch = []
    pics = out[spec[:, 0] == 2, 10:266] / 0.28
    wave = out[spec[:, 0] == 3, 10:1034].reshape(-1, 6144) / 0.28
    for j, panel in enumerate((pics, wave)):
        targets = spec[spec[:, 0] == 2 + j, 2][:: 1 if j == 0 else 6]
        x = np.zeros((len(panel), 2254), np.float32)
        if j == 0:
            x[:, :256] = panel
        else:
            x[:] = np.stack([features(v).ravel() for v in panel])
        blind = [[j, 0, 0, 0]] * len(x)
        pred = signal(model, tok, blind, x)[:, :10].argmax(1).cpu().numpy()
        batch.append(
            dict(
                task=["drawing", "speech"][j],
                correct=int((targets == pred).sum()),
                n=len(x),
                pred=pred.tolist(),
            )
        )
    return batch


@torch.inference_mode()
def language(model, tok):
    _, q = questions()
    p = text(model, tok, [prompt for prompt, _ in q])["residual"]
    path = Path.home() / "NeuronWorkshop/texts/eval_en.i32"
    tokens = torch.tensor(
        np.fromfile(path, dtype="<i4", count=512, offset=84000).astype("int64"),
        device="cuda",
    ).view(8, 64)
    o = observe(model, model.model.embed_tokens(tokens))["residual"][:, :-1].flatten(
        0, 1
    )
    y = torch.cat((p, o.float()))
    return torch.cat(
        [log_softmax(model.lm_head(z.half()).float(), -1).cpu() for z in y.split(48)]
    ), p


def compare(a, b, truth):
    ix = torch.arange(len(a))
    d = b[ix, truth] - a[ix, truth]
    left = a.argmax(1)
    right = b.argmax(1)
    kl = torch.cat(
        [(x.exp() * (x - y)).sum(1) for x, y in zip(a.split(32), b.split(32))]
    )
    return dict(
        n=len(ix),
        agree=int((left == right).sum()),
        base_correct=int((left == truth).sum()),
        edited_correct=int((right == truth).sum()),
        lost=torch.where((left == truth) & (right != truth))[0].tolist(),
        gained=torch.where((left != truth) & (right == truth))[0].tolist(),
        max_kl=float(kl.max()),
        kl=float(kl.mean()),
        max_abs_logp=float(d.abs().max()),
        nll_change=float(-d.mean()),
    )


@torch.inference_mode()
def check(root, folder, out):
    require(not out.exists(), "use a new audit folder")
    exp = json.loads((folder / "experiment.json").read_bytes())
    model, tok = load(folder)
    # No training files, weight donors or target pixels used to load the model.
    print("opened", exp["model"], flush=True)
    d = np.load(root / "bank.npz", allow_pickle=False)
    ix = d["spec"][:, 1] == 2
    spec = d["spec"][ix]
    raw = d["data"][ix]
    visible = raw.copy()
    visible[spec[:, 0] >= 2] = 0
    blinded = spec.copy()
    blinded[spec[:, 0] < 2, 2] = 0
    y = signal(model, tok, blinded, visible)
    again = signal(model, tok, blinded[::-1].copy(), visible[::-1].copy()).flip(0)
    n = spec[:, 0] < 2
    result = dict(
        model=exp["model"],
        step=exp["trained_at_step"],
        repeat_agreement=int((y[n, :10].argmax(1) == again[n, :10].argmax(1)).sum()),
        repeat_max_error=float((y - again).abs().max()),
    )
    result["roundtrip"] = roundtrip(model, tok, spec, y.cpu().numpy())
    print(result["roundtrip"], flush=True)
    edited, p = language(model, tok)
    if exp.get("last_width"):
        unextend(model, -1)
    unextend(model)
    ref, q = language(model, tok)
    raw_base = signal(model, tok, blinded, visible)
    del model
    torch.cuda.empty_cache()
    bench = setup(root)
    target = bench.d["truth"].cpu()
    result.update(
        probes=compare(ref[:40], edited[:40], target[:40]),
        english=compare(ref[40:], edited[40:], target[40:]),
        official_reference_error=float((q - bench.d["base_final"]).abs().max()),
    )
    for key, Y in [("native", y), ("reversed", again), ("original", raw_base)]:
        result[key] = report(bench.m[bench.test], Y, bench.dest[bench.test])
        print(key, compact(result[key]), flush=True)
    print(
        "language",
        result["probes"],
        result["english"],
        result["official_reference_error"],
        flush=True,
    )
    result["controls"] = {}
    for control, seed in [("donor", 72), ("shuffled", 72), ("identity", 72)] + [
        ("random", k) for k in (72, 73, 74, 75, 76)
    ]:
        params = dict(exp["primary"], control=control, seed=seed)
        w = bench.recipe(**params)
        scores = bench.scores(w, "reserve")
        result["controls"][control + str(seed)] = scores
        print(control, seed, compact(scores), flush=True)
        if control == "donor":
            result["ablate"] = {}
            for j in range(4):
                u = {k: v.clone() for k, v in w.items()}
                span = slice(
                    7168 + j * params["width"], 7168 + (j + 1) * params["width"]
                )
                for k, v in u.items():
                    if k == "down_proj.weight":
                        v[:, span] = 0
                    else:
                        v[span] = 0
                result["ablate"][str(j)] = compact(bench.scores(u, "reserve"))
            result["simulation_max_error"] = float(
                (bench.signal(bench.h[bench.test], w) - y).abs().max()
            )
    out.mkdir(parents=True)
    np.savez(out / "native.npz", spec=spec, signal=y.cpu().numpy())
    (out / "metrics.json").write_text(json.dumps(result, allow_nan=False, indent=1))
    print(
        "ablation", result["ablate"], "cache max error", result["simulation_max_error"]
    )


if __name__ == "__main__":
    check(*(Path(a) for a in sys.argv[1:]))
