"""Freeze evaluation arms first. Raw input, unrestricted next token, paired interventions, and rollback."""

from stimulus200 import *
from literal200 import verify_rectangles, rectangle_cut
from series200 import variant
from check200 import guard, compare
import argparse

ARMS = [
    "parent",
    "pure",
    "pure_null",
    "pure_no_fc1",
    "pure_no_fc2",
    "pure_shuffle_eye",
    "pure_shuffle_ear",
    "woven",
    "woven_null",
    "woven_no_fc1",
    "woven_no_fc2",
    "woven_no_visual",
    "woven_no_audio",
    "woven_no_binding",
    "woven_no_relay",
    "woven_no_late",
    "relay",
    "relay_null",
    "restored",
]
ARMS.insert(-1, "steady_woven")


def edit(name):
    tag = name.split("_")[0]
    root = LAB200 / (name if name.endswith("_null") or name == "steady_woven" else tag)
    s = patch(root)
    meta = read(root / "surgery.json")
    need(
        meta["stimuli"] == read(LAB200 / "paired/lock.json")["panel"], "unmatched task"
    )
    if "copied" in meta:
        need(
            sha(root / "lineage.safetensors") == meta["lineage"],
            "neuron indices changed",
        )
        need(
            verify_rectangles(s, load_file(root / "lineage.safetensors"), meta)
            == meta["copied"],
            "count mismatch",
        )
    if name.endswith(("fc1", "fc2")):
        return rectangle_cut(s, meta, name[-3:])
    if name.endswith("relay") and name.startswith("woven_"):
        return {k: v for k, v in s.items() if not k.startswith("7.")}
    if name.endswith("_late"):
        return {k: v for k, v in s.items() if not k.startswith(("33.", "34."))}
    for suffix, mode in [
        ("shuffle_ear", "scramble_ear"),
        ("shuffle_eye", "scramble_eye"),
        ("no_binding", "bind"),
        ("no_visual", "blind"),
        ("no_audio", "mute"),
    ]:
        if name.endswith(suffix):
            return variant(s, mode, meta["blocks"]["1"]["vision_width"])
    return s


def snapshot(m, sites):
    import hashlib

    return {
        str(i): [
            hashlib.sha256(t.detach().cpu().numpy().tobytes()).hexdigest()
            for t in refs(m.model.layers[i].mlp)
        ]
        for i in sites
    }


def metric(d, ids, preds):
    y = ids[d["test_target"]]
    stats = {}
    for name, p in preds.items():
        a = score(p, ids, d, "test")
        ok = p.eq(y)
        pair = p.view(-1, 2)
        a.update(
            answers_changed=int(pair[:, 0].ne(pair[:, 1]).sum()),
            left=int(ok[::2].sum()),
            right=int(ok[1::2].sum()),
            classes=[int(ok[d["test_target"] == c].sum()) for c in range(10)],
        )
        stats[name] = a
    return stats


def paired(preds, d, ids):
    y = ids[d["test_target"]]
    rng = np.random.default_rng(515511)
    pairs = {}
    for a, b in [
        ("pure", "pure_null"),
        ("woven", "woven_null"),
        ("relay", "relay_null"),
        ("woven", "pure"),
    ]:
        good, other = [preds[k].eq(y).long() for k in (a, b)]
        delta = (good - other).numpy().reshape(-1, 2).mean(1)
        boot = delta[rng.integers(0, len(delta), size=(10000, len(delta)))].mean(1)
        pairs[a + " vs " + b] = dict(
            wins=int((good > other).sum()),
            losses=int((other > good).sum()),
            difference=float(delta.mean()),
            pair_resampling_interval=np.quantile(boot, [0.025, 0.975]).tolist(),
        )
    return pairs


def raw(out):
    d = dataset()
    need(sha(PARENT200 / "model.safetensors") == HASH200, "parent drift")
    x = reencode(sensors(PARENT200, d), d, "test", 600)
    need(torch.isfinite(x).all(), "bad sensors")
    log("raw", x.shape, "maximum absolute change", float((x - d["test_x"]).abs().max()))
    save_file(
        {"x": x},
        out,
        metadata={
            "parent": HASH200,
            "panel": read(LAB200 / "paired/lock.json")["panel"],
        },
    )


def trials(out, stimuli):
    out.mkdir()
    d = dataset()
    with safe_open(stimuli, framework="pt") as f:
        need(
            f.metadata()
            == dict(parent=HASH200, panel=read(LAB200 / "paired/lock.json")["panel"]),
            "different raw source",
        )
        x = f.get_tensor("x")
    need(
        x.shape == d["test_x"].shape and (x - d["test_x"]).abs().max() < 0.02,
        "raw replay mismatch",
    )
    write(
        out / "protocol.json",
        dict(
            arms=ARMS,
            panel=read(LAB200 / "paired/lock.json"),
            parent=HASH200,
            stimuli=sha(stimuli),
            source=sha(__file__),
            weights={
                k: read(LAB200 / k / "surgery.json")["weights"]
                for k in (
                    "pure",
                    "pure_null",
                    "woven",
                    "woven_null",
                    "relay",
                    "relay_null",
                    "steady_woven",
                )
            },
        ),
    )
    m, tok = load_host(PARENT200)
    ids = word_ids(tok)
    orig = snapshot(m, [1, 3, 7, 33, 34])
    pred = {}
    for name in ARMS:
        journal = {} if name in ("parent", "restored") else operate(m, edit(name))
        try:
            pred[name] = respond(m, x, 150)
            stats = metric(d, ids, {name: pred[name]})[name]
            log(name, stats["hits"], stats["pairs"], stats["class_word"])
            write(
                out / (name + ".json"),
                dict(
                    stats=stats,
                    tokens=pred[name].tolist(),
                    words=[
                        tok.decode([int(z)], skip_special_tokens=False)
                        for z in pred[name]
                    ],
                ),
            )
        finally:
            restore(m, journal)
    need(
        torch.equal(pred["parent"], pred["restored"])
        and snapshot(m, [1, 3, 7, 33, 34]) == orig,
        "rollback mismatch",
    )
    stats = metric(d, ids, pred)
    write(
        out / "summary.json",
        dict(
            arms=stats,
            comparisons=paired(pred, d, ids),
            rollback=True,
            before_hashes=orig,
        ),
    )
    for name in ["parent", "steady_woven", "woven", "pure"]:
        undo = {} if name == "parent" else operate(m, edit(name))
        scores = guard(m, tok, out / (name + "-guard.json"))
        if name == "parent":
            ref = scores
        else:
            report = compare(ref, scores)
            log(name, report)
            write(out / (name + "-retention.json"), report)
        restore(m, undo)


if __name__ == "__main__":
    if sys.argv[1] == "raw":
        raw(Path(sys.argv[2]))
    else:
        trials(*map(Path, sys.argv[1:]))
