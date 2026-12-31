"""Search, merge, calibrate and serialize real 1.8.5 ONNX checkpoint branches."""
from __future__ import annotations
import numpy as np
import torch
from onnx import helper as oh
from onnx import numpy_helper as nh
from torch.nn import functional as F
from workshop_lab.speech.design import W1
from workshop_lab.speech.gain import sweep

def merge(*pairs):
    result = {}
    for gain, arm in pairs:
        if gain == 0:
            continue
        for k, (A, b) in arm.items():
            old = result.get(k, (0, 0))
            result[k] = (old[0] + gain * A, old[1] + gain * b)
    return result

def logits(acts, arm):
    return sum((F.linear(acts[k], A, b) for k, (A, b) in arm.items()))

def calibrate(z, y, penalty):
    z = z.detach().double()
    offset = torch.zeros(z.size(1), dtype=torch.double, requires_grad=True)
    slope = torch.zeros_like(offset, requires_grad=True)
    solver = torch.optim.LBFGS([offset, slope], max_iter=90, line_search_fn='strong_wolfe')

    def objective():
        solver.zero_grad()
        out = z * (1 + 0.35 * slope.tanh()) + offset
        loss = F.cross_entropy(out, y, reduction='sum') + penalty * (offset.square().sum() + slope.square().sum())
        loss.backward()
        return loss
    solver.step(objective)
    return ((1 + 0.35 * slope.tanh()).detach().float(), offset.detach().float())

def adjust(arm, g, b):
    result = {k: (A * g[:, None], v * g) for k, (A, v) in arm.items()}
    target = 'hidden'
    A, v = result[target]
    result[target] = (A, v + b)
    return result

def rescale(arm, features, base):
    z = logits(features, arm)
    gain = float(base.std(1).mean() / z.std(1).mean().clamp_min(1e-06))
    return (merge((gain, arm)), gain)

def compressed(graph,weight_name=W1):
    item = next((t for t in graph.initializer if t.name == weight_name))
    A = nh.to_array(item).copy()
    graph.initializer.remove(item)
    scale = np.maximum(abs(A).max(1) / 127, 1e-09).astype('f')
    q = np.rint(A / scale[:, None]).clip(-127, 127).astype('int8')
    for n, v in [('wsp.q', q), ('wsp.scale', scale), ('wsp.zero', np.zeros(len(q), dtype='int8'))]:
        graph.initializer.append(nh.from_array(v, n))
    graph.node.insert(0, oh.make_node('DequantizeLinear', ['wsp.q', 'wsp.scale', 'wsp.zero'], [weight_name], axis=0))

def diagnostics(y, base, z, *,protected=(),groups=None,crops=1):
    if base.shape!=z.shape or y.shape!=(len(base),) or crops<1 or len(y)%crops:
        raise ValueError("Invalid scores, labels or view count")
    u = base.argmax(1)
    v = z.argmax(1)
    hit = u == y
    win = v == y
    d = win.int() - hit.int()
    keep=torch.isin(y,torch.as_tensor(protected,device=y.device,dtype=y.dtype))
    cohorts=[torch.isin(y,torch.as_tensor(group,device=y.device,dtype=y.dtype))for group in (groups or [])]
    return dict(net=int(d.sum()),fixed=int((d>0).sum()),lost=int((d<0).sum()),correct=int(win.sum()),
        protected=int(d[keep].sum()),per_crop=d.reshape(-1,crops).sum(0).tolist(),
        regions=[int(d[mask].sum())for mask in cohorts],ce=float(F.cross_entropy(z,y)))

def merit(v):
    return v['net'] - 0.16 * v['lost'] + min(0, v['protected']) * 2 + 1.5 * sum((min(0, t) for t in v['per_crop'])) + sum((min(0, t) for t in v['regions']))

def select(base, y, arms, events, phase, **groups):
    grid = np.linspace(0, 1, 101)
    ranked = []
    for name, z in arms:
        fixed, lost = sweep(base.detach().cpu().numpy(),z.detach().cpu().numpy(),y.detach().cpu().numpy(),grid)
        raw = fixed - 1.16 * lost
        shortlist = set(np.argsort(-raw, kind='stable')[:6].tolist()) | {0, 10, 25, 50, 75, 100}
        local = []
        for i in sorted(shortlist):
            t = float(grid[i])
            d = diagnostics(y, base, (1 - t) * base + t * z,**groups)
            local.append(dict(name=name, gain=t, merit=merit(d), **d))
        winner = max(local, key=lambda r: (r['merit'], -r['lost'], -r['ce']))
        events.append(dict(stage=phase, setting=winner, fixed=fixed.tolist(), lost=lost.tolist()))
        ranked.append(winner)
    return sorted(ranked, key=lambda r: (r['merit'], -r['lost'], -r['ce']), reverse=True)

__all__ = ['merge', 'logits', 'calibrate', 'adjust', 'rescale', 'compressed', 'diagnostics', 'merit', 'select']
