from base199 import *
from load198 import *
from fit195 import artifacts, make_content
from optic199 import Optic
from safetensors.torch import save_file
from torch.nn import functional as F


@torch.no_grad()
def draw(pool, n, held=False):
    ids = torch.arange(n, device="cuda")
    # The underlying generator's original withheld pairs also stay out of this readout's training data.
    shape = torch.randint(12, (n, 3), device="cuda")
    offsets = torch.tensor([1, 5] if held else [0, 2, 3, 4, 6, 7], device="cuda")
    color = (
        shape * 3 + offsets[torch.randint(len(offsets), (n, 3), device="cuda")]
    ) % 8
    glyph = pool[shape, color]
    size = 0.66 + torch.rand(n, 3, device="cuda") * 0.49
    axis = torch.randint(2, (n,), device="cuda")
    main = (
        torch.tensor([-0.6, 0, 0.6], device="cuda")
        + (torch.rand(n, 3, device="cuda") - 0.5) * 0.17
    )
    other = (torch.rand(n, 3, device="cuda") - 0.5) * 0.45
    other[:, 1] *= 0.6
    skew = (torch.rand(n, 1, device="cuda") - 0.5) * 1.29
    other = (other + skew * main).clamp(-0.6, 0.6)
    pos = torch.stack([main, other], -1)
    pos = torch.where(axis[:, None, None].bool(), pos.flip(-1), pos)
    ind = torch.rand(n, 3, device="cuda").argsort(-1)
    q = torch.tensor([[0, 1, 2], [3, 1, 4]], device="cuda")[axis]
    return (
        glyph[ids[:, None], ind],
        pos[ids[:, None], ind],
        size[ids[:, None], ind],
        color,
        q,
    )


@torch.no_grad()
def assets():
    art, reps, _ = artifacts()
    a = torch.arange(12, device="cuda")[:, None].expand(12, 8)
    b = torch.arange(8, device="cuda")[None].expand_as(a)
    from paint193 import latents

    table = latents(art, reps["shape"][a.flatten()], reps["color"][b.flatten()]).view(
        12, 8, 4, 16, 16
    )
    with safe_open(SOURCE / "model.safetensors", framework="pt") as f:
        plan = {
            k[5:]: f.get_tensor(k).cuda()
            for k in f.keys()
            if k.startswith("mind.") and not k.startswith("mind.thought.")
        }
    inner = get_network(plan)
    return inner, table


def fit(out, steps):
    out.mkdir()
    torch.manual_seed(533171)
    inner, table = assets()
    net = Optic().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.0001)
    write(
        out / "protocol.json",
        dict(
            steps=steps,
            source=ARCHIVE,
            code=sha(__file__),
            holdout=[1, 5],
            test_seed=128873,
        ),
    )
    for i in range(steps):
        with torch.no_grad():
            z, p, s, t, q = draw(table, 48)
            x = inner.paint(z, p, s) - inner.background
            x = x + torch.randn_like(x) * 0.018
        y, a = net(x)
        scores = y[torch.arange(len(q), device=x.device)[:, None], q]
        loss = F.cross_entropy(scores.reshape(-1, 8), t.flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        sch.step()
        if i % 200 == 0:
            log(i, round(float(loss.detach()), 4), int((scores.argmax(-1) == t).sum()))
    save_file(net.cpu().state_dict(), out / "weights.safetensors")
    write(
        out / "lock.json",
        dict(
            weights=sha(out / "weights.safetensors"),
            protocol=sha(out / "protocol.json"),
        ),
    )
    net.eval().cuda()
    torch.manual_seed(128873)
    hits = torch.zeros(5, 3, dtype=torch.long, device="cuda")
    with torch.no_grad():
        for _ in range(16):
            z, p, s, t, q = draw(table, 64, True)
            x = inner.paint(z, p, s) - inner.background
            pred = net(x)[0].argmax(-1)
            for j, w in enumerate([pred, pred.roll(1, 0)]):
                picked = w[torch.arange(len(q), device="cuda")[:, None], q]
                hits[:, j].scatter_add_(0, q.flatten(), (picked == t).flatten().long())
            hits[:, 2].scatter_add_(0, q.flatten(), torch.ones_like(q.flatten()))
    log(hits.tolist(), hits.sum(0).tolist())
    write(out / "check.json", dict(per_slot=hits.tolist(), total=hits.sum(0).tolist()))


if __name__ == "__main__":
    fit(Path(sys.argv[1]), int(sys.argv[2]))
