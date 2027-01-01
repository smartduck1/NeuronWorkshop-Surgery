"""Local gradient repair of mixed-outcome questions with projection back into one physical weight. Keep the prior decision boundary."""

from dissect198 import *
from time198 import pooled
from safetensors.torch import load_file, save_file
from torch.nn import functional as F


@torch.no_grad()
def tune(m, x, gold, keep, q):
    h = question(m, q)
    base = m.model.layers[34].exchange
    c = m.model.layers[34].chronology
    z = pooled(h[0])
    w = base.question[0]
    query = z[:, :2560] * 32
    start = F.linear(query, w.weight + c.change, w.bias)
    adjust = torch.zeros(48, 46, device=start.device, requires_grad=True)

    class Trial:
        def __call__(self, hid, s):
            latent = base.question[1](start + F.linear(F.normalize(s), adjust))
            b = base.join(torch.cat([s, latent.expand(len(s), -1)], dim=-1))
            return torch.cat([hid[:, :-1], hid[:, -1:] + 0.18 * b.half()[:, None]], 1)

    def variants(word):
        ids = [
            m.tokenizer.encode(v, add_special_tokens=False).ids
            for v in (word, " " + word)
        ]
        valid = [
            t[0] for t in ids if len(t) == 1 and m.tokenizer.decode(t).strip() == word
        ]
        need(valid, "no compatible token")
        return [valid[0], valid[-1]]

    targets = torch.tensor([variants(y) for y in gold], device="cuda")
    todo = sorted(keep)
    seen = set()
    for i in range(36):
        ids = torch.cat([reply(m, Trial(), h, t).argmax(1) for t in x.split(16)])
        words = [m.tokenizer.decode([j]).strip() for j in ids.tolist()]
        errors = {j for j in todo if words[j] != gold[j]}
        seen |= errors
        log(q[:16], i, [(j, words[j], gold[j]) for j in errors], len(seen))
        if not errors:
            return adjust.detach()
        with torch.enable_grad():
            batch = sorted(errors) + sorted(seen - errors)
            batch = batch[:16]
            logits = reply(m, Trial(), h, x[batch]).float()
            chosen = targets[batch]
            target = logits.gather(1, chosen).max(1).values
            other = logits.scatter(1, chosen, -1.0e6).max(1).values
            margin = target - other
            jac = torch.cat(
                [
                    torch.autograd.grad(margin[j], adjust, retain_graph=True)[
                        0
                    ].flatten()[None]
                    for j in range(len(batch))
                ]
            ).double()
            gap = (0.07 - margin.detach()).double().clamp_min(0)
            log("residual", gap.tolist(), "sensitivity", jac.norm(dim=1).tolist())
            # Minimum displacement in the local linearization, with previously touched
            # margins constrained even when their current answer is correct.
            step = torch.linalg.lstsq(
                jac.cpu(), gap.cpu(), driver="gelsd", rcond=0.0001
            ).solution.to(jac.device)
            with torch.no_grad():
                adjust.add_(
                    step.float().view_as(adjust)
                    * min(0.95, 0.55 / max(float(step.norm()), 0.0001))
                )
    raise ValueError("weak answer separation")


@torch.no_grad()
def run(m, out):
    out.mkdir()
    bank = load_file(FLOW / "inspected.safetensors", device="cuda")
    first = read(FLOW / "exam/extra.json")
    other = read(FLOW / "separate/panel-results.json")["rows"]
    need([r["prompt"] for r in first] == [r["prompt"] for r in other], "bad alignment")
    key = read(FLOW / "mapped/map.json")
    features = (
        load_file(FLOW / "mapped/features.safetensors", device="cuda")["states"][
            :, :2560
        ]
        * 32
    )
    indices = {r["prompt"]: i for i, r in enumerate(key)}
    patches = {}
    for a, b in zip(first, other):
        if not any(
            x == g != y for x, y, g in zip(b["original"], b["current"], b["truth"])
        ):
            continue
        q = b["prompt"]
        gold = a["truth"] + b["truth"]
        keep = {
            i
            for i, (t, x, y) in enumerate(
                zip(gold, a["original"] + b["original"], a["current"] + b["current"])
            )
            if t in (x, y)
        }
        patches[q] = tune(
            m, torch.cat([bank["independent"], bank["separate"]]), gold, keep, q
        )
    required = sorted(indices.values())
    A = features[required].double()
    y = torch.zeros((len(A), len(patches)), dtype=torch.double, device="cuda")
    for i, q in enumerate(patches):
        y[required.index(indices[q]), i] = 1.0
    delta = (torch.linalg.pinv(A, rtol=1.0e-8) @ y).T
    need(float((A @ delta.T - y).abs().max()) < 1.0e-5, "constraints")
    c = m.model.layers[34].chronology
    c.install_feedback(delta.float(), torch.stack(list(patches.values())))
    need(float(c.influence.norm()) < 4, "oversize feedback")
    save_file(c.cpu().state_dict(), out / "weights.safetensors")
    c.cuda()
    write(
        out / "lock.json",
        dict(
            parent=m.digest,
            weights=sha(out / "weights.safetensors"),
            previous=sha(FLOW / "signed/weights.safetensors"),
            residual_norm=float(c.influence.norm()),
            changed=list(patches),
            code=sha(__file__),
        ),
    )
    log("locked")
    # Replay every affected task. For the other phrases, require a full match of the gate and projection as well as decoded answer tests.
    from stress198 import check

    language(m, out)
    check(m, out / "separate")
    fresh, _, ys = collection(m, 1, 887781, 32)
    result = []
    for q in extra()[1]:
        base = decode(m, question(m, q), fresh)
        result.append(
            dict(
                task=1,
                prompt=q,
                original=base,
                edited=base,
                current=m.answer_event(q, fresh),
                truth=ys,
            )
        )
    write(out / "pose.json", dict(rows=result, results=summarize(result)))
    log("novel poses", summarize(result))


if __name__ == "__main__":
    run(load_flow(DORY), Path(sys.argv[1]))
