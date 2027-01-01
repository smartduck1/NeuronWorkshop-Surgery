"""An isolated feedback experiment for a floating-point output head. No service runs."""

from __future__ import annotations

import torch


class ActiveZone:
    """A sandbox copy. Call update as an idle-time batch, never concurrently with inference."""

    def __init__(self, weight, *, k=12, seed=1, silent=0.0, delta=True, rescue=8):
        if (
            weight.layout != torch.strided
            or weight.ndim != 2
            or weight.device.type != "cpu"
            or weight.dtype != torch.float32
            or not weight.numel()
            or not torch.isfinite(weight).all()
        ):
            raise ValueError("Need a finite, dense CPU FP32 output matrix")
        if not (
            type(k) is int
            and 1 <= k <= weight.shape[1]
            and type(rescue) is int
            and 0 <= rescue <= 128
            and 0 <= silent <= 1
        ):
            raise ValueError("Invalid active zone options")
        self.k, self.silent, self.delta, self.rescue = k, silent, delta, rescue
        self.base = weight.detach().contiguous().clone()
        self.weight = self.base.clone()
        self.heat = torch.ones_like(self.weight)
        self.credit = torch.zeros_like(self.weight)
        self.random = torch.Generator().manual_seed(seed)
        self.revision = 0
        self.rounds = 0
        self.last = None

    def _snapshot(self):
        return (
            self.weight.clone(),
            self.heat.clone(),
            self.credit.clone(),
            self.random.get_state(),
            self.rounds,
        )

    def undo_if_current(self, revision):
        """Reject one identified transaction, including its counters and random choices."""
        if type(revision) is not int or self.last is None or revision != self.revision:
            return False
        self.weight, self.heat, self.credit, state, self.rounds = self.last
        self.random.set_state(state)
        self.last = None
        self.revision += 1
        return True

    @torch.no_grad()
    def update(self, previous, current, chosen, votes):
        """Accept transition rows, proposed token IDs and {-1,0,+1} feedback only."""
        m, n = self.weight.shape
        for arr in (previous, current):
            if (
                arr.dtype != torch.float32
                or arr.device.type != "cpu"
                or arr.ndim != 2
                or arr.shape[1] != n
                or not arr.numel()
                or not torch.isfinite(arr).all()
            ):
                raise ValueError("Nonempty finite CPU FP32 activations required")
        if (
            previous.shape != current.shape
            or chosen.shape != (len(current),)
            or chosen.shape != votes.shape
            or chosen.dtype != torch.long
            or chosen.device.type != "cpu"
            or votes.device.type != "cpu"
            or (chosen < 0).any()
            or (chosen >= m).any()
            or not ((votes == -1) | (votes == 0) | (votes == 1)).all()
        ):
            raise ValueError("Invalid choices or feedback")
        contrast = (current - previous).abs() if self.delta else current.abs()
        norm = current.abs()
        score = contrast + 0.05 * norm
        score *= 1 + self.heat[chosen].log1p() * 0.1
        score *= torch.where(self.credit[chosen] < 0, 0.1, 1.0)
        score.masked_fill_(current == 0, -1)
        if not torch.isfinite(score).all():
            raise ValueError("Activation score overflow")
        ids = score.topk(self.k, dim=-1).indices
        val = current.gather(1, ids)
        keep = val != 0
        # A normalized local edit of the selected token logit. No correct labels enter this rule.
        gain = torch.where(votes == 0, self.silent, votes.float())[:, None]
        change = 0.20 * gain * val / val.square().sum(1, keepdim=True).clamp_min(0.25)
        idx = (chosen[:, None] * n + ids)[keep]
        dw = torch.zeros_like(self.weight)
        dw.view(-1).index_add_(0, idx, change[keep])
        if not torch.isfinite(dw).all():
            raise ValueError("Unstable feedback, no update")
        self.last = self._snapshot()
        self.weight = (self.weight + dw.clamp(-0.02, 0.02)).clamp(
            self.base - 0.04, self.base + 0.04
        )
        local = votes[:, None].expand_as(ids)[keep].float()
        self.credit.view(-1).index_add_(0, idx, local)
        self.credit.clamp_(-4, 4)
        self.heat.view(-1).index_add_(0, idx, torch.where(local == 0, 1.0, local * 3))
        self.heat.clamp_(min=1)
        self.rounds += 1
        self.revision += 1
        rescued = 0
        if self.rounds % 4 == 0:
            if self.heat.max() > 32:
                self.heat.sub_(4).clamp_(min=1)
            if self.rescue:
                negative = torch.where(self.credit.view(-1) < 0)[0]
                pick = negative[
                    torch.randperm(len(negative), generator=self.random)[: self.rescue]
                ]
                rescued = len(pick)
                self.credit.view(-1)[pick] = 0.1 + 0.4 * torch.rand(
                    rescued, generator=self.random
                )
        return {
            "revision": self.revision,
            "rescued": rescued,
            "touched": int(dw.count_nonzero()),
            "active": int((self.weight != self.base).sum()),
        }
