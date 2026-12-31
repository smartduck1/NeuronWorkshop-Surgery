"""A learned internal recovery rule for sparse faults in groups of neural connections."""

from __future__ import annotations

import torch
from study import Net, freeze, read, restore, setup, store
from torch import nn
from torch.nn import functional as F

N = 32
CHECKS = 8
STEPS = 10
TRAIN = (157, 179)
HOLD = (199, 229, 263)


def group(matrix):
    # Interleave consecutive neurons across tiles. No list of affected indices is provided.
    return matrix.reshape(N, -1, matrix.size(1)).transpose(0, 1).contiguous()


def ungroup(tiles):
    return tiles.transpose(0, 1).reshape(-1, tiles.size(2))


def contact(m):
    return torch.cat((m.a.weight, m.a.bias[:, None], m.b.weight.T), dim=1)


@torch.no_grad()
def install(m, w):
    if w.shape != (m.a.out_features, 385) or not torch.isfinite(w).all():
        raise ValueError("Invalid connection array")
    m.a.weight.copy_(w[:, :256])
    m.a.bias.copy_(w[:, 256])
    m.b.weight.copy_(w[:, 257:].T)


class HealingRule(nn.Module):
    """Trainable compression matrix and ten recurrent local masking updates."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Parameter(F.normalize(torch.randn(CHECKS, N), dim=0))
        self.step = nn.Parameter(torch.linspace(-0.5, -1.0, STEPS))
        self.threshold = nn.Parameter(torch.linspace(0.4, -0.3, STEPS))
        self.slope = nn.Parameter(torch.zeros(STEPS))

    def code(self):
        return F.normalize(self.encoder, dim=0)

    def decode(self, error):
        e = self.code()
        d = e.T @ error
        steps = 0.08 + 0.88 * torch.sigmoid(self.step)
        thresholds = 0.15 + 0.7 * torch.sigmoid(self.threshold)
        slopes = 8 + 40 * torch.sigmoid(self.slope)
        x = torch.zeros_like(d)
        outs = []
        for i in range(STEPS):
            g = e.T @ (error - e @ x)
            proposal = x + steps[i] * g
            energy = proposal.norm(dim=-1, keepdim=True)
            z = energy / energy.amax(1, keepdim=True).clamp_min(1e-12)
            mask = torch.sigmoid(slopes[i] * (z - thresholds[i]))
            x = proposal * mask
            outs.append(x)
        return outs, mask

    def forward(self, error):
        # The learned mask nominates cells. Shared residual updates refine only these cells.
        outs, mask = self.decode(error)
        support = (mask >= 0.5).float()
        e = self.code()
        estimate = outs[-1] * support
        gram = e.T @ e
        bound = (
            (gram.abs()[None] * support.transpose(1, 2) * support)
            .sum(-1)
            .amax(1)
            .clamp_min(1.0)
        )
        rate = 1.3 / bound[:, None, None]
        for _ in range(80):
            estimate = estimate + rate * support * (e.T @ (error - e @ estimate))
        return estimate, support


class Resilient(Net):
    """One network with a compact internal sketch. Intended for CPU inference."""

    def __init__(self, width):
        if width % N:
            raise ValueError("Training width must be a multiple of 32")
        super().__init__(width)
        self.rule = HealingRule()
        self.register_buffer("memory", torch.zeros(width // N, CHECKS, 385))
        self.last = {}

    @classmethod
    def from_net(cls, m, rule):
        obj = cls(m.a.out_features)
        for part in ("embed", "a", "b"):
            getattr(obj, part).load_state_dict(getattr(m, part).state_dict())
        obj.rule.load_state_dict(rule.state_dict())
        obj.eval()
        obj.commit()
        return obj

    @torch.no_grad()
    def commit(self):
        """Replace the memory only after intentionally accepting a new, verified revision."""
        raw = contact(self)
        if not torch.isfinite(raw).all() or not all(
            torch.isfinite(p).all() for p in self.rule.parameters()
        ):
            raise ValueError("Nonfinite model")
        self.memory.copy_(self.rule.code() @ group(raw))

    @torch.no_grad()
    def recover(self):
        blocks = group(contact(self))
        if (
            not torch.isfinite(blocks).all()
            or not torch.isfinite(self.memory).all()
            or not all(torch.isfinite(p).all() for p in self.rule.parameters())
        ):
            raise ValueError("Nonfinite state")
        e = self.rule.code()
        error = e @ blocks - self.memory
        norm = error.flatten(1).norm(dim=1)
        affected = norm > 2e-5
        self.last = {
            "observed": int(affected.sum()),
            "corrected": 0,
            "abstained": 0,
            "selected": 0,
        }
        if not affected.any():
            return
        estimated, active = self.rule(error[affected])
        repaired = blocks[affected] - estimated
        residual = (e @ repaired - self.memory[affected]).flatten(1).norm(dim=1)
        # Reject a guess if the observations cannot support it.
        accepted = (
            (residual < norm[affected] * 0.0005 + 1e-5)
            & (active.sum((1, 2)) <= 5)
            & torch.isfinite(residual)
        )
        ix = affected.nonzero().flatten()[accepted]
        blocks[ix] = repaired[accepted]
        if len(ix):
            install(self, ungroup(blocks))
        self.last.update(
            corrected=len(ix),
            abstained=int((~accepted).sum()),
            selected=int(active[accepted].sum()),
        )

    def forward(self, x):
        if self.training or torch.is_grad_enabled():
            raise RuntimeError(
                "Run a verified model in evaluation mode under torch.no_grad()"
            )
        self.recover()
        return super().forward(x)


def tile_examples(folder):
    # Use only two seeds' clean growth histories, never the three held-out seeds.
    out = []
    for seed in TRAIN:
        cycles = read(folder / f"cycles/{seed}/results.json")["cycles"]
        for c in cycles:
            net = restore(folder, c["clean"]["checkpoint"])
            out.append(contact(net).detach())
    return torch.cat(out)


def train_rule(folder):
    torch.manual_seed(4815)
    w = tile_examples(folder)
    rule = HealingRule()
    optimizer = torch.optim.Adam(rule.parameters(), lr=0.009)
    trace = []
    for it in range(801):
        samples = 48
        target = torch.randint(1, 5, (samples, 1))
        ranks = torch.rand(samples, N).argsort(1)
        active = (ranks < target).float().unsqueeze(2)
        bank = w[torch.randint(len(w), (samples, N))][
            :, :, torch.randperm(w.shape[1])[:32]
        ]
        rnd = torch.randn_like(bank)
        # Whole-cell erasures, sign changes and noise share a sparse contact structure.
        pattern = torch.where(
            torch.rand(samples, 1, 1) < 0.5, bank / bank.std().clamp_min(0.0001), rnd
        )
        change = pattern * active * (0.7 + 0.6 * torch.rand(samples, N, 1))
        code = rule.code()
        estimate, q = rule.decode(code @ change)
        scale = change.square().mean().clamp_min(1e-6)
        loss = sum((v - change).square().mean() / scale for v in estimate[-3:]) / 3
        objective = (
            loss
            + 0.4 * F.binary_cross_entropy(q, active)
            + 0.01 * (code @ code.T - 4 * torch.eye(CHECKS)).square().mean()
        )
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(rule.parameters(), 1.0)
        optimizer.step()
        if it in (0, 50, 100, 200, 400, 600, 800):
            trace.append(
                {
                    "step": it,
                    "normalized_mse": float(loss.detach()),
                    "mask_errors": int(((q.detach() > 0.5) != active.bool()).sum()),
                }
            )
    return rule.eval(), trace


def run(folder):
    dest = folder / "healing/trained.json"
    if dest.exists():
        return
    rule, trace = train_rule(folder)
    record = read(folder / f"cycles/{TRAIN[0]}/results.json")["cycles"][0]["clean"][
        "checkpoint"
    ]
    parent = restore(folder, record)
    model = Resilient.from_net(parent, rule)
    manifest = freeze(folder, model, "healing/example")
    manifest["kind"] = "resilient"
    print(trace, flush=True)
    store(
        dest,
        {
            "checkpoint": manifest,
            "train": TRAIN,
            "holdout": HOLD,
            "trace": trace,
            "coefficients": sum(p.numel() for p in rule.parameters()),
        },
    )


if __name__ == "__main__":
    run(setup(__doc__))
