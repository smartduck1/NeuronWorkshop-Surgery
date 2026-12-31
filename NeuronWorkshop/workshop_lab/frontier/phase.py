"""Compile decoder phase and encoder language contrasts separately by ridge regression."""
from __future__ import annotations
import torch
from torch.nn import functional as F
from workshop_lab.frontier.capture import layers
from workshop_lab.frontier.constraints import delta
from workshop_lab.frontier.constraints import gate_fit
from workshop_lab.frontier.constraints import logits
from workshop_lab.frontier.constraints import ridge

def factorized(fit, val):
    for pack in (fit,val):
        if pack['x'].ndim!=3 or pack['x'].shape[1]!=2 or len(pack['x'])!=len(pack['y']):
            raise ValueError("Provide a pair of time steps per training example")
    gate, gate_report = gate_fit(fit, val)
    keep = fit['y'] >= 0
    dev = val['y'] >= 0
    x = fit['x'][keep]
    n=int(fit['y'][keep].max())+1
    if n<2 or n!=len(torch.unique(fit['y'][keep])) or (val["y"][dev]>=n).any() or fit['x'].shape[1]!=2 or val['logits'].shape[-1]!=n+1:
        raise ValueError("Require two time steps, one column per class and a stop column")
    eye=torch.eye(2,device=x.device)
    phase_candidates = []
    for lam in (0.001, 0.01, 0.1, 1.0):
        u = ridge(x.flatten(0, 1), eye.repeat(len(x), 1), lam)
        error = float((val['x'][dev] @ u - eye).abs().amax())
        phase_candidates.append((error, lam, u))
    err, alpha, u = min(phase_candidates, key=lambda r: r[0])
    labels = F.one_hot(fit['y'][keep],n).float()-1/n
    results = []
    target = val['y'][dev]
    best = None
    for layer in layers(fit,val):
        e = fit['e' + str(layer)][keep]
        center = e.mean(0)
        for beta in (0.001, 0.01, 0.1, 1.0):
            contrast = ridge(e - center, labels, beta)
            z = (val['e' + str(layer)][dev] - center) @ contrast
            pred = z.argmax(1)
            sep = z[torch.arange(len(target),device=target.device), target] - z.masked_fill(F.one_hot(target,n).bool(), -torch.inf).amax(1)
            key = (int((pred == target).sum()), float(torch.quantile(sep, 0.05) / sep.abs().mean().clamp_min(1e-9)))
            row = dict(layer=layer, ridge=beta, accuracy=key[0], relative_tail=key[1])
            results.append(row)
            if best is None or key > best[0]:
                best = (key, row, center, contrast)
    _, spec, center, contrast = best
    score = (fit['e' + str(spec['layer'])][keep] - center) @ contrast
    contrast = contrast / score.norm(dim=1).median().clamp_min(1e-06)
    proposals = []
    winner = None
    for base_gain in (4.0, 8.0, 12.0, 16.0, 20.0):
        for lang_gain in (6.0, 12.0, 18.0, 24.0):
            D = torch.stack([u[:, 0]] * n + [u[:, 1]]) * base_gain
            E = F.pad(contrast.T, (0, 0, 0, 1)) * lang_gain
            state = {**gate, 'D': D, 'E': E.contiguous(), 'center': center, 'phase': u[:, 0].contiguous(), 'language_layer': torch.tensor(spec['layer'],device=x.device)}
            v = logits(val).clone()
            v[:,:,:n+1] += delta(state, val)
            y = torch.stack([target, torch.full_like(target,n)], 1).flatten()
            scores = v[dev].flatten(0, 1)
            gaps = (scores[torch.arange(len(y),device=y.device), y] - scores.masked_fill(F.one_hot(y,n+2).bool(), -torch.inf).amax(1)).view(-1, 2)
            least = gaps.min(1).values
            rec = dict(emission=base_gain, language=lang_gain, min_margin=float(least.min()), correct=int((least > 0).sum()), robust=int((least >= 4).sum()))
            proposals.append(rec)
            key = (rec['correct'], rec['robust'], -base_gain - lang_gain)
            if winner is None or key > winner[0]:
                winner = (key, state, rec)
    return (winner[1], dict(gate=gate_report, phase_ridge=alpha, phase_error=err, language=spec, language_grid=results, selection=winner[2], proposals=proposals))

__all__ = ['factorized']
