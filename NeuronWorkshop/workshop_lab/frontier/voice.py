"""Quantize, fit and evaluate voice readouts and compare routing policies."""
from __future__ import annotations
import torch
from torch.nn import functional as F
CROPS = (2, 4, 12)
W1, B1, W2, B2 = ('net.1.weight', 'net.1.bias', 'net.4.weight', 'net.4.bias')

def normalize(x, w):
    return (torch.cat((x[..., :x.shape[-1]//2], x[..., x.shape[-1]//2:].clamp_min(0.001)), -1) - w['mu']) / w['sd']

def teacher(x, w):
    return F.linear(F.gelu(F.linear(x, w[W1], w[B1])), w[W2], w[B2])

def calibration(items, w):
    width=w['mu'].numel()+1
    num=w[W2].shape[0]
    gram=torch.zeros((width,width),device=w[W2].device,dtype=torch.double)
    rhs=gram.new_zeros((width,2*num))
    count = 0
    for batch, y, s in items:
        x = normalize(batch.flatten(0, 1), w)
        t = teacher(x, w)
        t = t - t.mean(1, keepdim=True)
        labels = torch.full_like(t, -1 / num)
        if type(y)is int:
            if not 0<=y<num:raise ValueError('Invalid label')
            labels[:,y]+=1
        else:
            idx=torch.as_tensor(y,device=t.device,dtype=torch.long).reshape(-1)
            if len(idx)==len(batch):idx=idx.repeat_interleave(batch.shape[1])
            if len(idx)!=len(labels)or idx.min()<0 or idx.max()>=num:raise ValueError("Invalid labels")
            labels[torch.arange(len(labels),device=t.device),idx]+=1
        a = F.pad(x.double(), (0, 1), value=1)
        gram.addmm_(a.T, a)
        rhs.addmm_(a.T, torch.cat([t, labels], 1).double())
        count += len(batch)
    if not count:
        raise ValueError('Empty calibration set')
    scale = (rhs[-1, :num].abs().mean() / gram[-1, -1]).item()
    return (gram, rhs, count, scale)

def quantize(mat):
    if mat.ndim!=2 or not mat.numel()or not torch.isfinite(mat).all():raise ValueError('Nonfinite or invalid matrix')
    mat=mat.float()
    s = (mat.abs().amax(1) / 127).clamp_min(1e-10)
    codes = (mat / s[:, None]).round().clamp(-127, 127).to(torch.int8)
    return (codes, s)

def readout(gram, rhs, ridge, mix):
    reg = gram.diagonal()[:-1].mean() * ridge
    lhs = gram.clone()
    lhs.diagonal()[:-1].add_(reg)
    sol = torch.cholesky_solve(rhs, torch.linalg.cholesky(lhs)).float()
    soft, labels = sol.chunk(2, 1)
    relative = soft[:-1].norm() / labels[:-1].norm().clamp_min(1e-12)
    coeff = (1 - mix) * soft + mix * relative * labels
    code, s = quantize(coeff[:-1].T.contiguous())
    bias = coeff[-1] + (coeff[:-1].T - code.float() * s[:, None]) @ (gram[-1, :-1] / gram[-1, -1]).float()
    return (code, s, bias)

def predict(x, params):
    code, s, bias = params
    return F.linear(x, code.float() * s[:, None], bias)

def performance(logits, y, src):
    hit = logits.argmax(-1) == y[:, None]
    return torch.stack([hit[src == i].double().mean(0) for i in src.unique()])

def choose(gram, rhs, x, y, src):
    grid = []
    best = -1
    for ridge in (0.01, 0.1, 1.0, 4.0, 16.0):
        for mix in (0.0, 0.5, 1.0):
            params = readout(gram, rhs, ridge, mix)
            logits = predict(x, params)
            values = performance(logits, y, src)
            metric = float(0.7 * values.mean() + 0.3 * values.min())
            grid.append(dict(ridge=ridge, label_mix=mix, accuracies=values.tolist(), merit=metric))
            if metric > best:
                best = metric
                winner = grid[-1]
                weights = params
    z = predict(x, weights)
    labels = y.repeat_interleave(z.size(1))
    t = min(torch.logspace(-1.5, 1.2, 81).tolist(), key=lambda v: float(F.cross_entropy(z.flatten(0, 1) / v, labels)))
    code, s, bias = weights
    return ((code, s / t, bias / t), dict(grid=grid, selection=winner, temperature=t))

def policy(probs,thresholds,*,costs=None):
    if probs.ndim!=3 or len(thresholds)!=probs.shape[1]-1:raise ValueError("One threshold per early step")
    if costs is None:costs=CROPS if probs.shape[1]==3 else list(range(1,probs.shape[1]+1))
    if len(costs)!=probs.shape[1]:raise ValueError("One cost per step")
    conf,ids=probs.max(2)
    first=conf>=probs.new_tensor([*thresholds,-1.])
    idx=first.int().argmax(1)
    return ids[torch.arange(len(idx),device=idx.device),idx],probs.new_tensor(costs)[idx]


def schedule(probs,y,src,loss,*,costs=None,options=(0.,.5,.65,.75,.8,.85,.9,.94,.96,.98,.99,.995,.999,1.01)):
    import itertools
    if not options or probs.ndim!=3 or probs.shape[1]<1 or loss<0 or len(options)**(probs.shape[1]-1)>50000:
        raise ValueError("Invalid schedule or grid too large, narrow threshold choices")
    hit=probs[:,-1].argmax(-1)==y
    choices=[]
    for thresholds in itertools.product(options,repeat=probs.shape[1]-1):
        prediction,crops=policy(probs,thresholds,costs=costs)
        gains=[float(((prediction==y).float()-hit.float())[src==i].mean())for i in src.unique()]
        if min(gains)>=-loss:choices.append((float(crops.float().mean()),-min(gains),thresholds))
    if not choices:raise ValueError("No acceptable schedule")
    cost,neg,thresholds=min(choices)
    return dict(thresholds=list(thresholds),mean_requested=cost,worst_delta=-neg,selection_tolerance=loss)

def tally(y, base, pred, codes):
    previous = base == y
    current = pred == y
    return dict(n=len(y), original=int(previous.sum()), correct=int(current.sum()), improvements=int((current & ~previous).sum()), regressions=int((previous & ~current).sum()), per_language={code: [int(((y == i) & previous).sum()), int(((y == i) & current).sum()), int((y == i).sum())] for i, code in enumerate(codes) if (y == i).any()})

__all__ = ['normalize', 'teacher', 'calibration', 'quantize', 'readout', 'predict', 'performance', 'choose', 'policy', 'schedule', 'tally']
