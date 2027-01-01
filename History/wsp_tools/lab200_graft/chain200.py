"""Replay one failing code prefix under a factorial intervention on three sets of weights."""

from stimulus200 import *
from functional import tasks
from itertools import combinations


@torch.no_grad()
def localize(m, tok, out, task="code.stable", repeat=0):
    qs = list(tasks(seed=191337).values())
    seq = [(item, trial) for trial in (0, 1) for item in qs]
    texts = [
        "<|im_start|>user\n"
        + ("Solve this precisely. " if trial else "")
        + item["prompt"]
        + "<|im_end|>\n<|im_start|>assistant\n<think></think>"
        for item, trial in seq
    ]
    xs = [tok.encode(t, add_special_tokens=False).ids for t in texts]
    n = max(map(len, xs))
    inp = torch.tensor([[11] * (n - len(x)) + x for x in xs], device="cuda")
    mask = torch.tensor([[0] * (n - len(x)) + [1] * len(x) for x in xs], device="cuda")
    pos = next(
        (
            i
            for i, (item, trial) in enumerate(seq)
            if item["id"] == task and trial == repeat
        ),
        None,
    )
    need(
        pos is not None,
        "choose a question from " + ", ".join(item["id"] for item in qs),
    )
    old = patch(LAB200 / "woven")
    stable = patch(LAB200 / "steady_woven")
    edits = {k for k in old if not torch.equal(old[k], stable[k])}
    sites = [7, 33, 34]
    need(edits == {f"{i}.gate_proj.weight" for i in sites}, "unexpected intervention")
    rows = []
    for count in range(4):
        for revised in combinations(sites, count):
            current = {}
            for i in sites:
                current.update(
                    {
                        k: v
                        for k, v in (stable if i in revised else old).items()
                        if k.startswith(str(i) + ".")
                    }
                )
            journal = operate(m, current)
            probes = []
            stats = {}

            def hook(i):
                def observe(mlp, args):
                    h = args[0][pos : pos + 1, -1]
                    idx = current[str(i) + ".indices"]
                    g = (mlp.gate_proj(h) * (mlp.suv_scale * mlp.suv_gate))[:, idx]
                    stats[str(i)] = dict(
                        max_pre_silu=float(g.max()), open_cells=int((g > 0).sum())
                    )

                return observe

            try:
                for i in sites:
                    probes.append(
                        m.model.layers[i].mlp.register_forward_pre_hook(hook(i))
                    )
                result = m.generate(
                    input_ids=inp,
                    attention_mask=mask,
                    max_new_tokens=1,
                    do_sample=False,
                    pad_token_id=11,
                    eos_token_id=[2, 11],
                    use_cache=True,
                )
                first = result[:, n].cpu().tolist()
                word = tok.decode([first[pos]], skip_special_tokens=False)
                rows.append(
                    dict(
                        repaired=list(revised), word=word, sites=stats, all_tokens=first
                    )
                )
                log(revised, repr(word), stats)
            finally:
                for p in probes:
                    p.remove()
                restore(m, journal)
    write(out, dict(item=task, trial=repeat, position=pos, conditions=rows))


def run(folder, trial, out, task="code.stable", repeat=0, only=False):
    out.mkdir()
    m, tok = load_host(folder)
    exp = read(folder / "experiment.json")
    need(
        exp["delta"] == read(LAB200 / "steady_woven/surgery.json")["weights"],
        "expected steady gates",
    )
    localize(m, tok, out / "chain.json", task, repeat)
    if only:
        return
    d = dataset()
    prefixes = sensors(folder)
    x = reencode(prefixes, d, "test", 600)
    y = respond(m, x, 150)
    ref = read(trial / "steady_woven.json")["tokens"]
    check = dict(
        sha=exp["model"],
        same=sum(z == w for z, w in zip(ref, y.tolist(), strict=True)),
        n=len(y),
        score=score(y, word_ids(tok), d, "test"),
    )
    log("baked replay", check)
    write(out / "baked.json", check)
    need(check["same"] == len(y), "baked decisions changed")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    for k in ("folder", "trial", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--task", default="code.stable")
    p.add_argument("--repeat", type=int, default=0, choices=[0, 1])
    p.add_argument(
        "--only", action="store_true", help="Skip the pixel and waveform replay"
    )
    run(**vars(p.parse_args()))
