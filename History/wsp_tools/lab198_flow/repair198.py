from base198 import *
from load197 import *
from rescue197 import (
    panel,
    temporary,
    PARAM,
    inputs,
    paint,
    frame,
    target,
    teacher,
    colors,
)
from phrases198 import training, novel, reserved
from safetensors.torch import load_file, save_file
from torch.nn import functional as F
from collections import defaultdict
import numpy as np


def visual_cases(m):
    feat, y, fold, *_ = inputs()
    feat = feat[fold == 2]
    y = y[fold == 2]
    ix = torch.cat([torch.where(y == k)[0][176:] for k in range(4)])
    torch.manual_seed(790021)
    p = frame(torch.randn(len(ix), 6, device="cuda"))
    rgb = paint(p, m.visual_atlas(), torch.randint(3, (len(ix),), device="cuda"))
    truth = teacher(target(y[ix])) @ p
    return torch.cat(
        [
            m.predict(rgb[b : b + 16], feat[ix][b : b + 16])[-1]
            for b in range(0, len(p), 16)
        ]
    )


def prior():
    data = []
    for key in ["new", "prior", "independent"]:
        for r in read(RUN / (key + ".json")):
            data.append(
                dict(
                    panel=key,
                    task=r["task"],
                    prompt=r["question"],
                    original=r["baseline"],
                    edited=r["edited"],
                    truth=r["truth"],
                )
            )
    data += read(RUN / "audit.json")["rows"]
    return data


def decode(m, h, signal):
    return [
        m.tokenizer.decode([j]).strip()
        for j in torch.cat(
            [
                reply(m, m.model.layers[34].exchange, h, x).argmax(1)
                for x in signal.split(16)
            ]
        ).tolist()
    ]


def reverse(m, h, signal, targets, required):
    # A single 48-vector controls the entire prompt. Fit a displacement using gradients through the original final two blocks.
    block = m.model.layers[34].exchange
    vec = F.normalize(h[0][:, -1].float()) * 32
    w = block.question[0]
    start = w(vec).detach()
    goal = torch.tensor(
        [m.tokenizer.encode(a, add_special_tokens=False).ids[-1] for a in targets],
        device="cuda",
    )
    delta = torch.zeros_like(start, requires_grad=True)

    class Shift(nn.Module):
        def forward(self, state, payload):
            q = block.question[1](start + delta).expand(len(payload), -1)
            change = block.join(torch.cat([payload, q], 1))
            return torch.cat(
                [state[:, :-1], state[:, -1:] + 0.18 * change.half()[:, None]], 1
            )

    def evaluate():
        with torch.no_grad():
            a = torch.cat([reply(m, Shift(), h, p).argmax(1) for p in signal.split(16)])
            return [m.tokenizer.decode([j]).strip() for j in a.tolist()]

    opt = torch.optim.Adam([delta], lr=0.035)
    for i in range(60):
        words = evaluate()
        bad = [j for j in required if words[j] != targets[j]]
        log("local", i, len(bad), sum(a == b for a, b in zip(words, targets)))
        if not bad:
            return delta.detach()[0]
        with torch.enable_grad():
            ix = bad[:12]
            logits = reply(m, Shift(), h, signal[ix]).float()
            loss = F.cross_entropy(logits, goal[ix]) + 0.05 * delta.square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    raise ValueError("no joint solution yet")


@torch.no_grad()
def run(m, dest):
    dest.mkdir()
    lock = read(RUN / "lock.json")
    need(
        lock["parent"] == read(WORLD / "DoryWorld/experiment.json")["model"]
        and lock["edit"] == sha(RUN / "edit.safetensors"),
        "lineage",
    )
    old = load_file(RUN / "edit.safetensors", device="cuda")["delta"]
    data = prior()
    known = set(lock["freeze"] + lock["keep"]) | {r["prompt"] for r in data}
    novel_words = sum(reserved(), [])
    need(not known.intersection(novel_words), "held overlap")
    qbad = sorted(
        {
            r["prompt"]
            for r in data
            if any(
                t == a != b for a, b, t in zip(r["original"], r["edited"], r["truth"])
            )
        }
    )
    x1, _ = panel(m, "independent")
    x2 = visual_cases(m)
    cache = {}

    def get(q):
        if q not in cache:
            cache[q] = question(m, q)
        return cache[q]

    def vector(q):
        return F.normalize(get(q)[0][:, -1].float()) * 32

    restored = {}
    for q in qbad:
        rows = [r for r in data if r["prompt"] == q]
        need([r["panel"] for r in rows] == ["wording", "new_poses"], "unexpected cases")
        target_words = sum([r["truth"] for r in rows], [])
        must = [
            j
            for j, (a, b, t) in enumerate(
                zip(
                    sum([r["original"] for r in rows], []),
                    sum([r["edited"] for r in rows], []),
                    target_words,
                )
            )
            if t in (a, b)
        ]
        wins = sum(
            a != t == b
            for r in rows
            for a, b, t in zip(r["original"], r["edited"], r["truth"])
        )
        desired = (
            reverse(m, get(q), torch.cat([x1[0], x2]), target_words, must)
            if wins
            else old.new_zeros(len(old))
        )
        restored[q] = desired
        log("fit", q, wins, len(must), float(desired.norm()))
    order = sorted(known)
    mat = torch.cat([vector(q) for q in order]).double()
    target_change = torch.zeros(
        (len(order), len(old)), device="cuda", dtype=torch.double
    )
    for q, v in restored.items():
        target_change[order.index(q)] = (
            v.double() - mat[order.index(q)] @ old.double().T
        )
    corr = (torch.linalg.pinv(mat, rtol=1.0e-8) @ target_change).T
    error = float((mat @ corr.T - target_change).abs().max())
    change = (old + corr.float()).contiguous()
    need(
        error < 1.0e-5 and float(change.norm() / m.get_parameter(PARAM).norm()) < 0.65,
        "norm or fit",
    )
    save_file({"delta": change.cpu()}, dest / "edit.safetensors")
    write(
        dest / "lock.json",
        dict(
            parent=m.digest,
            source=lock["edit"],
            digest=sha(dest / "edit.safetensors"),
            protected=len(known),
            mixed=qbad,
            rank=int(torch.linalg.matrix_rank(change)),
            relative=float(change.norm() / m.get_parameter(PARAM).norm()),
            error=error,
            parameter=PARAM,
            reserved=reserved(),
        ),
    )
    log("locked", error)
    timeq = training() + [(s, t) for t, group in enumerate(novel()) for s in group]
    need(len(set(q for q, t in timeq)) == len(timeq), "duplicate time questions")
    vec = []
    for q, t in timeq:
        states = question(m, q)[0].float()
        vec.append(
            torch.cat(
                [F.normalize(states[:, -1]), F.normalize(states.mean(1))], 1
            ).cpu()
        )
    save_file({"features": torch.cat(vec)}, dest / "time.safetensors")
    write(
        dest / "time.json",
        dict(questions=timeq, n=len(training()), sha=sha(dest / "time.safetensors")),
    )
    log("time features", len(vec))
    store = {
        "independent": x1,
        "wording": x1,
        "replay": x1,
        "new_poses": [x2] * 4,
        "replay_poses": [x2] * 4,
    }
    for name in ["new", "prior"]:
        store[name] = panel(m, name)[0]
    findings = []
    for i, r in enumerate(data):
        q = r["prompt"]
        signal = store[r["panel"]][r["task"]]
        with temporary(m, PARAM, change):
            words = decode(m, get(q), signal)
        findings.append(dict(panel=r["panel"], prompt=q, task=r["task"], words=words))
        if not i % 25:
            log("replay", i, len(data))
    write(dest / "outputs.json", findings)
    fresh = []
    xs, ys = panel(m, "independent")
    for task, grp in enumerate(reserved()):
        for q in grp:
            b = decode(m, get(q), xs[task])
            with temporary(m, PARAM, change):
                e = decode(m, get(q), xs[task])
            fresh.append(
                dict(prompt=q, task=task, original=b, edited=e, truth=ys[task])
            )
    write(dest / "fresh.json", fresh)
    log("all done")


if __name__ == "__main__":
    run(load_world(), Path(sys.argv[1]))
