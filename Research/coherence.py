"""Disambiguate coherent faults by checking short sets of encoder columns against the residual."""

from itertools import combinations

import torch
from challenge import CrossCheck
from counterpath import FRESH
from healing import HOLD, Resilient, contact, group, install, ungroup
from stress import compare
from study import corpus, file_hash, read, restore, setup, store


def candidates(e, size):
    ids = torch.tensor(list(combinations(range(32), size)))
    sub = e.double().T[ids].transpose(1, 2)
    q, _ = torch.linalg.qr(sub, mode="reduced")
    return ids, q


class Coherent(CrossCheck):
    """Bounded fallback. Stop if multiple equally short supports fit the observation."""

    def forward(self, error):
        guess, mask = super().forward(error)
        e = self.code()
        bad = (error - e @ guess).flatten(1).norm(dim=1) > error.flatten(1).norm(
            dim=1
        ) * 0.0003 + 1e-5
        if not bad.any():
            return guess, mask
        ix = bad.nonzero().flatten()
        diff = error[ix].double()
        u, s, _ = torch.linalg.svd(diff, full_matrices=False)
        # A group with >3 independent disturbances cannot have a <=3 cell explanation.
        live = s[:, 3] < s[:, 0] * 1e-4 + 2e-6
        for size in (1, 2, 3):
            if not live.any():
                break
            ids, q = candidates(e, size)
            proj = q.transpose(1, 2) @ u[live, :, :3].permute(1, 0, 2).reshape(8, -1)
            energy = proj.view(len(ids), size, -1, 3).square().sum(dim=1)
            residual = ((1 - energy).clamp_min(0) * s[live, :3].square()).sum(2).sqrt()
            good = residual < (s[live, 0] * 1e-4 + 3e-6)
            for j, k in enumerate(live.nonzero().flatten().tolist()):
                n = int(good[:, j].sum())
                if n == 0:
                    continue
                live[k] = False
                if n != 1:
                    continue
                row = ix[k]
                match = ids[good[:, j]][0]
                basis = e.double()[:, match]
                v = torch.linalg.lstsq(basis, diff[k], driver="gels").solution
                if (basis @ v - diff[k]).norm() > diff[k].norm() * 2e-4 + 1e-5:
                    continue
                guess[row].zero_()
                mask[row].zero_()
                guess[row, match] = v.float()
                mask[row, match] = 1
        return guess, mask


def disturbances(clean, seed):
    g = torch.Generator().manual_seed(9612 + seed)
    w = contact(clean)
    t = group(w)
    noise = torch.randn(t.shape, generator=g) * 0.019
    ranks = torch.rand(t.shape[:2], generator=g).argsort(1).unsqueeze(-1)
    for k in (2, 3, 4):
        yield f"same{k}", ungroup(t + (ranks < k) * noise[:, :1])
    amplitude = torch.rand(ranks.shape, generator=g) * 1.8 - 0.9
    yield "signed3", ungroup(t + (ranks < 3) * noise[:, :1] * amplitude)
    yield "span2", ungroup(t + (ranks < 3) * (noise[:, :1] * amplitude + noise[:, 1:2]))
    yield "independent5", ungroup(t + (ranks < 5) * noise)
    yield "overload", ungroup(t + (ranks < 7) * noise)
    yield "all", ungroup(t + noise * 0.12)
    yield "clean", w


@torch.no_grad()
def run(folder):
    record = read(folder / "healing/trained.json")["checkpoint"]
    rule = restore(folder, record).rule
    lock = folder / "healing/coherent-lock.json"
    store(
        lock,
        {
            "checkpoint": record,
            "seeds": HOLD,
            "pair": FRESH[2],
            "capacity": 5,
            "enumerate_max": 3,
            "methods": ["combined", "coherent"],
        },
    )
    d = corpus(folder, pair=FRESH[2])
    examples = torch.cat([d[k + "_test"][::8] for k in ("old", "new")])
    x, y = examples[:, 1:-1], examples[:, -1]
    runs = []
    for seed in HOLD:
        curves = read(folder / f"cycles/{seed}/results.json")["cycles"]
        for i, r in enumerate(curves):
            clean = restore(folder, r["clean"]["checkpoint"])
            ref = clean(x)
            for name, w in disturbances(clean, seed * 100 + i):
                row = {"fault": name, "seed": seed, "cycle": i + 1}
                for method, cls in [("combined", CrossCheck), ("coherent", Coherent)]:
                    model = Resilient.from_net(clean, rule)
                    model.rule = cls().eval()
                    model.rule.load_state_dict(rule.state_dict())
                    install(model, w)
                    damaged = model.b(model.hidden(x))
                    after = model(x)
                    row[method] = {
                        **model.last,
                        **compare(ref, damaged, after, y),
                        "remaining": float((contact(model) - contact(clean)).norm()),
                    }
                runs.append(row)
        print("Coherence", seed, flush=True)
    store(folder / "healing/coherent.json", {"lock": file_hash(lock), "runs": runs})


if __name__ == "__main__":
    run(setup(__doc__))
