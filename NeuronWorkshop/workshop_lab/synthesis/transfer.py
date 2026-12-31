"""Evaluate a dense transfer with paired calibration activations and a separate validation split."""
from __future__ import annotations
import torch
import numpy as np
from workshop_lab.synthesis.surgery import transplant
from workshop_lab.synthesis.surgery import collapse
from workshop_core.common import require as need

def fit(donor, weight, pairs, *, limit=0.1, leak=0.001, ridge=0.01):
    donor,weight=donor.detach().cpu(),weight.detach().cpu()
    need(weight.is_floating_point() and donor.is_floating_point(),'Floating matrices required')
    need(0 < limit <= 1 and 0 <= leak <= 1, 'invalid limits')

    def mat(k):
        a = torch.as_tensor(pairs[k], dtype=torch.float64).detach().cpu()
        need(a.ndim == 2 and a.numel() > 0 and torch.isfinite(a).all(), k + ' invalid')
        return a
    ids=np.asarray(pairs['source_ids'])
    host_ids=np.asarray(pairs['host_ids'])
    split=np.asarray(pairs['holdout'])
    x = mat('source')
    y = mat('host')
    guard = mat('protected')
    need(ids.shape == host_ids.shape == split.shape == (len(x),) and len(y) == len(x) and np.array_equal(ids, host_ids) and (len(set(ids.tolist())) == len(x)), 'unpaired, duplicate or unsorted IDs')
    need(np.isin(split, [0, 1]).all() and min(sum(split == 1), sum(split == 0)) >= 3, 'need disjoint training and test rows')
    tr = split == 0
    for data in [x, y]:
        rows = data.contiguous().numpy()
        need(set(map(bytes, rows[tr])).isdisjoint(map(bytes, rows[~tr])), 'activation repeated across splits')
    projection = mat('output_map')
    need(projection.shape == (len(weight), len(donor)) and weight.shape[1] == y.shape[1] == guard.shape[1] and (x.shape[1] == donor.shape[1]), 'wrong activation or output map dimensions')
    mapped = projection @ donor.double()
    old = weight.double()
    z = torch.cat((x, y), 1)
    operator = torch.cat((mapped, -old), 1)
    raw = transplant(operator, z[tr], y[tr], guard, ridge=ridge)
    need(old.norm() > 0 and raw.norm() > 1e-12, 'zero direction')
    step = min(1.0, float(limit * old.norm() / raw.norm()))
    candidate = (old + step * raw).to(weight.dtype)
    need(torch.isfinite(candidate).all(), 'nonfinite stored edit')
    actual = candidate.double() - old
    ratio = float(actual.norm() / old.norm())
    leakage = float((guard @ actual.T).norm(dim=1).max() / (guard @ old.T).norm(dim=1).mean().clamp_min(1e-10))
    truth = x[~tr] @ mapped.T
    before = y[~tr] @ old.T
    after = y[~tr] @ candidate.double().T
    flags = collapse(truth.float(), after.float(), gain_max=5.0)
    a, b = [(t - truth).square().mean(1) for t in [before, after]]
    reasons = list(flags['flags'])
    if leakage > leak:
        reasons.append('protected output drift')
    if ratio > limit + 1e-07 or ratio == 0:
        reasons.append('stored norm')
    if b.mean() >= a.mean():
        reasons.append('no held-out gain')
    if (b > a + 1e-08).any():
        reasons.append('worse held-out case')
    return (candidate, dict(accepted=not reasons, reasons=reasons, step=step, stored_ratio=ratio, guard_leak=leakage, base_mse=float(a.mean()), candidate_mse=float(b.mean()), held_out=len(a), gains=int((b < a).sum()), losses=int((b > a + 1e-08).sum()), health=flags))

__all__ = ['fit']
