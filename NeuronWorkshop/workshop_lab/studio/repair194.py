"""Keep complementary wins by fitting a constrained correction to the existing final transport matrix."""
from __future__ import annotations
from workshop_core.common import require as need
import torch
import torch.nn.functional as F

def protect(x, score, y, keep, margin=6.0, *, strict=True):
    need(x.ndim == score.ndim == 2 and len(x) == len(score) == len(y) and (y.shape == keep.shape == (len(x),)) and (keep.dtype == torch.bool) and keep.any(), 'invalid constraints')
    need(score.shape[1] >= 2 and y.dtype == torch.long and (y.min() >= 0) and (y.max() < score.shape[1]), 'invalid classes')
    need(torch.isfinite(x).all() and torch.isfinite(score).all() and (margin > 0), 'invalid scores')
    y = y[keep]
    x = x[keep].double()
    score = score[keep].double()
    need((x.norm(dim=1) > 1e-09).all(), 'zero feature cannot be moved')
    step = torch.zeros((x.shape[1], score.shape[1]), dtype=torch.float64, device=x.device)
    target = F.one_hot(y, score.shape[1]).bool()
    initial = score.gather(1, y[:, None]) - score.masked_fill(target, -torch.inf).amax(1, keepdim=True)
    goal = torch.where(initial <= 0, margin, (initial * 0.5).clamp(0.8, margin)).flatten()
    trace = []
    for it in range(60):
        z = score + x @ step
        bad = z.masked_fill(target, -torch.inf).argmax(1)
        diff = goal - (z.gather(1, y[:, None]) - z.gather(1, bad[:, None])).flatten()
        ids = torch.where(diff > 0.0001)[0]
        trace.append(int(len(ids)))
        if not len(ids):
            break
        for i in ids[diff[ids].argsort(descending=True)]:
            v = x[i]
            s = score[i] + v @ step
            j = int(s.masked_fill(target[i], -torch.inf).argmax())
            amt = float(goal[i] - s[y[i]] + s[j])
            if amt > 0:
                update = v * (0.52 * amt / float(v @ v))
                step[:, y[i]] += update
                step[:, j] -= update
    need(torch.isfinite(step).all(), 'bad correction')
    rounded=step.float()
    actual=score+x@rounded.double()
    residual=actual.gather(1,y[:,None]).flatten()-actual.masked_fill(target,-torch.inf).amax(1)
    if strict:need(bool(torch.isfinite(rounded).all()and torch.all(residual>=goal-1e-4)and torch.all(residual>0)),'Conflicting or unrepresentable constraints')
    return (rounded, trace)

def summary(p, y, base):
    ok = p == y
    b = base == y
    return dict(correct=int(ok.sum()), wins=torch.where(ok & ~b)[0].tolist(), losses=torch.where(~ok & b)[0].tolist(), pred=p.tolist())

__all__ = ['protect', 'summary']
