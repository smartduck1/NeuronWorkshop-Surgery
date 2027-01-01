"""Frozen held-out data, intervention checks and pose metrics. External to forward inference."""

from load196 import *
from fit_eye196 import random_pose
from fit_turn196 import angles, teacher, commands
from fit_exchange196 import leading
from fit_ears196 import inputs, target, report
from capture196 import speech, songs, sounds
from paint193 import save_image
from music194 import soundfile
import gc


def stats(e):
    return dict(
        n=e.numel(),
        mean=float(e.mean()),
        median=float(e.median()),
        p90=float(e.quantile(0.9)),
        max=float(e.max()),
        within5=int((e <= 5).sum()),
        over45=int((e > 45).sum()),
    )


@torch.no_grad()
def physics(m):
    block = m.model.layers[19]
    x = commands(2048)
    ref = teacher(x)
    pred = torch.cat([block.turn(block.mlp, z) for z in x.split(64)])
    er = angles(ref, pred)
    wrong = torch.cat([block.turn(m.model.layers[18].mlp, z) for z in x.split(64)])
    result = dict(
        single=stats(er),
        swapped_block=stats(angles(ref, wrong)),
        identity=stats(angles(ref, torch.eye(3, device="cuda")[None])),
    )
    start = random_pose(192)
    seq = commands(192 * 8).view(192, 8, 3) * 0.5
    current = start
    for cmd in seq.unbind(1):
        current = teacher(cmd) @ current
    actual = block.turn.roll(block.mlp, start, seq)[:, -1]
    result["eight"] = stats(angles(current, actual))
    step = F.normalize(torch.randn(192, 3, device="cuda"), dim=1) * 2.0 / 72
    one = block.turn(block.mlp, step)
    result["loop72"] = stats(angles(torch.linalg.matrix_power(one, 72) @ start, start))
    result["closure_absolute"] = stats(
        angles(
            block.turn(block.mlp, step * 36) @ block.turn(block.mlp, step * 36) @ start,
            start,
        )
    )
    result["orthogonality"] = float(
        (pred @ pred.transpose(1, 2) - torch.eye(3, device="cuda")).abs().max()
    )
    result["det_min"] = float(torch.linalg.det(pred).min())
    return result


@torch.no_grad()
def views(m):
    block = m.model.layers[19]
    atlas = m.visual_atlas()
    results = {}
    for j, key in enumerate(FINISH + ["low_light", "long_box", "unseen_mix"]):
        ref = random_pose(240)
        kinds = (
            torch.full((240,), j, device="cuda", dtype=torch.long)
            if j < 3
            else torch.arange(240, device="cuda") % 3
        )
        ext = (
            ref.new_tensor([[1.0, 0.70, 1.17]]).expand(240, 3)
            if key == "long_box"
            else None
        )
        samples = []
        values = []
        for i in range(0, 240, 24):
            sub = slice(i, i + 24)
            art = atlas if key != "unseen_mix" else 0.5 * (atlas + atlas.roll(6, 0))
            rgb = paint(
                ref[sub],
                art,
                kinds[sub],
                64,
                extent=ext[sub] if ext is not None else None,
            )
            if key == "low_light":
                rgb = (rgb * 0.62 + torch.randn_like(rgb) * 0.035).clamp(0, 1)
            a, b, _, _ = look(block, rgb, atlas)
            u = look(block, rgb, atlas, "uniform")[1]
            bad = look(block, rgb, atlas, "mismatch")[1]
            samples.append(torch.stack([a, b, u, bad], 1))
        pred = torch.cat(samples)
        error = angles(ref[:, None], pred)
        hit = leading(pred.flatten(0, 1)).reshape(240, 4) == leading(ref)[:, None]
        results[key] = dict(
            first=stats(error[:, 0]),
            review=stats(error[:, 1]),
            uniform=stats(error[:, 2]),
            shuffled=stats(error[:, 3]),
            face_hits=hit.sum(0).tolist(),
            improved=int((error[:, 1] < error[:, 0]).sum()),
            rescued=int((~hit[:, 0] & hit[:, 1]).sum()),
            damaged=int((hit[:, 0] & ~hit[:, 1]).sum()),
            error=error.tolist(),
        )
        log(
            key,
            results[key]["first"]["mean"],
            results[key]["review"]["mean"],
            results[key]["face_hits"],
        )
    return results


@torch.no_grad()
def held(m):
    x, y, f, rows, removed = inputs()
    chosen = {r["key"]: i for i, r in enumerate(rows) if r["split"] == 2}
    features = {}
    motion = {}
    words = {}
    trials = []
    keys = []
    for source in [speech, sounds, songs]:

        def flush():
            if not trials:
                return
            a = torch.tensor(np.stack(trials), device="cuda")
            z = acoustic(m.recognizer.model.encoder, m.mel_bank, a.view(-1, 20480))
            z = z.view(len(trials), -1, 2304).mean(1)
            features.update(zip(keys, z.unbind()))
            trials.clear()
            keys.clear()

        for key, cls, fold, wave in source():
            if key not in chosen:
                continue
            trials.append(wave)
            keys.append(key)
            if len(trials) * len(wave) >= 20480 * 64:
                flush()
        flush()
        log(source.__name__, len(features))
    need(set(features) == set(chosen), "missed recordings")
    names = list(chosen)
    feat = torch.stack([features[k] for k in names])
    y = y[f == 2]
    block = m.model.layers[19]
    ys = [block.hearing(block.mlp, v) for v in feat.split(128)]
    logits = torch.cat([z for z, r in ys])
    moves = torch.cat([r for z, r in ys])
    cache_peak = float((feat - x[f == 2]).abs().max())
    hits = report(logits, y)
    ctrl = report(
        torch.cat(
            [block.hearing(m.model.layers[18].mlp, v)[0] for v in feat.split(128)]
        ),
        y,
    )
    log("hearing", [(a["correct"], a["n"]) for a in hits], cache_peak)
    result = dict(
        held=hits,
        swapped_block=ctrl,
        peak_cache_diff=cache_peak,
        excluded=len(removed),
        keys=names,
        actual=y.tolist(),
        pred=logits.argmax(1).tolist(),
        motor=moves.tolist(),
    )
    return result, feat, y, logits


def metrics(labels, pred):
    return dict(
        n=len(labels),
        correct=sum(a == b for a, b in zip(labels, pred)),
        truth=labels,
        words=pred,
    )


def colors(states):
    return [NAMES[i] for i in leading(states).tolist()]


@torch.no_grad()
def paired(m, feat, y, logits):
    # Exactly four recorded directions from disjoint speakers per random unseen cube view.
    block = m.model.layers[19]
    k = 80
    ids = torch.cat([torch.where(y == j)[0][:k] for j in range(4)])
    need(len(ids) == 4 * k, "insufficient commands")
    x = feat[ids]
    labels = y[ids]
    p = random_pose(k).repeat(4, 1, 1)
    kinds = (torch.arange(k, device="cuda") % 3).repeat(4)
    q = teacher(target(labels)) @ p
    rgb = paint(p, m.visual_atlas(), kinds)

    def predict(v, a, review=True):
        out = [
            m.predict(v[i : i + 20], a[i : i + 20], review)
            for i in range(0, len(a), 20)
        ]
        return [torch.cat(chunk) for chunk in zip(*out)]

    before, after, heard, act, joined = predict(rgb, x)
    wrong = joined.view(4, k, -1)[[1, 0, 3, 2]].flatten(0, 1)
    other = predict(rgb.roll(17, 0), x)[-1]
    blank = predict(rgb, torch.zeros_like(x))[-1]
    plain = predict(rgb, x, False)[-1]
    source = colors(p)
    expected = colors(q)
    data = {}
    for name, ask, payload, truth in [
        ("before", ASK[0], joined, source),
        ("future", ASK[1], joined, expected),
        ("changed_voice", ASK[1], wrong, expected),
        ("changed_image", ASK[1], other, expected),
        ("no_sound", ASK[1], blank, expected),
        ("one_look", ASK[1], plain, expected),
        (
            "paraphrase",
            "After rotating, which color will be nearest the viewer?",
            joined,
            expected,
        ),
        ("command", ASK[3], joined, [WORDS[i] for i in labels.tolist()]),
    ]:
        data[name] = metrics(truth, utter(m, ask, payload))
        log(name, data[name]["correct"], len(truth))
    data["state"] = metrics(expected, colors(after))
    data["known_start"] = metrics(expected, colors(block.turn(block.mlp, act) @ p))
    data["unchanged"] = metrics(expected, colors(before))
    data["orientation"] = stats(angles(after, q))
    data["which"] = ids.tolist()
    data["poses"] = p.tolist()
    # Language readout across all three input types using a balanced sample.
    ix = torch.cat(
        [
            torch.where((y >= a) & (y < b))[0][:72]
            for a, b in [(0, 8), (8, 18), (18, 28)]
        ]
    )
    payload = compose(p[: len(ix)], q[: len(ix)], logits[ix])
    data["domain"] = metrics(
        ["speech" if j < 8 else "sound" if j < 18 else "music" for j in y[ix].tolist()],
        utter(m, ASK[2], payload),
    )
    return data


@torch.no_grad()
def battery(m, dest):
    torch.manual_seed(291673)
    write(
        dest / "protocol.json",
        dict(
            seed=291673,
            model=m.digest,
            code=sha(__file__),
            manifest=sha(SENSE / "experiment.json"),
            speakers="separated by filename speaker prefix",
            styles=FINISH,
        ),
    )
    out = physics(m)
    write(dest / "rotation.json", out)
    log("single", out["single"], "loop", out["loop72"])
    write(dest / "visual.json", views(m))
    gc.collect()
    torch.cuda.empty_cache()
    results, feat, y, z = held(m)
    write(dest / "audio.json", results)
    write(dest / "paired.json", paired(m, feat, y, z))
    log("done with battery")


if __name__ == "__main__":
    dest = Path(sys.argv[1])
    dest.mkdir()
    battery(load_sense(), dest)
