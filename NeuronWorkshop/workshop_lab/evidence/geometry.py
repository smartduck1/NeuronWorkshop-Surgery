"""Measure effective LoRA changes without expanding a dense layer. Include runtime scales and inactive paths."""
from __future__ import annotations
import math
import numpy as np
from workshop_lab.evidence.verdict import require

def array(obj, k):
    dtype, shape = obj.spec[k]
    if dtype == 'BF16':
        x = np.frombuffer(obj.tensor(k), '<u2')
        return (x.astype('<u4') << 16).view('<f4').astype('float64').reshape(shape)
    return np.frombuffer(obj.tensor(k), '<f4' if dtype == 'F32' else '<f2').astype('float64').reshape(shape)

def geometry(a, b, c, d):
    """Compare B A to D C via two thin QR factorizations, including non-square or different ranks."""
    a, b, c, d = [np.asarray(x, dtype=np.float64) for x in (a, b, c, d)]
    require(all((x.ndim == 2 and x.size and np.isfinite(x).all() for x in (a, b, c, d))), 'invalid low-rank layer')
    require(b.shape[1] == a.shape[0] and d.shape[1] == c.shape[0] and (b.shape[0] == d.shape[0]) and (a.shape[1] == c.shape[1]), 'incompatible factors')
    rank = a.shape[0]
    l = np.linalg.qr(np.hstack([b, d]), mode='r')
    r = np.linalg.qr(np.hstack([a.T, c.T]), mode='r')
    base = l[:, :rank] @ r[:, :rank].T
    other = l[:, rank:] @ r[:, rank:].T
    x = float(np.linalg.norm(base))
    y = float(np.linalg.norm(other))
    s = np.linalg.svd(other - base, compute_uv=False)
    delta = float(np.linalg.norm(s))
    tiny = max(x, y) * 1e-12
    zero = delta <= tiny
    e = np.cumsum(s * s)
    return dict(base=x, other=y, delta=delta, relative=delta / x if x else None, cosine=float(np.clip(np.sum(base * other) / (x * y), -1, 1)) if x and y else None, operator_norm=float(s[0]), effective_zero=zero, rank_95=0 if zero else int(np.searchsorted(e, 0.95 * e[-1])) + 1, stable_rank=0 if zero else float(e[-1] / s[0] ** 2))

def measure(left,right,*,links=None,group=None,scales=None,gates=()):
    """Compare named matrix factors from mappings or tensor readers, including actual scales."""
    rows=[]
    def names(obj):return set(obj.spec if hasattr(obj,"spec") else obj)
    def fetch(obj,k):
        if hasattr(obj,"spec"):return array(obj,k)
        v=obj[k]
        if hasattr(v,"detach"):v=v.detach().cpu().double().numpy()
        return np.asarray(v,np.float64)
    if links is None:
        links={}
        for name in names(left)|names(right):
            for a,b in [(".lora_A.weight",".lora_B.weight"),(".lora_A",".lora_B"),("_a.weight","_b.weight")]:
                if name.endswith(a):links[name]=name[:-len(a)]+b
    require(bool(links),"Supply a mapping between A and B factor keys")
    for name,companion in sorted(links.items()):
        require({name,companion}<=names(left)&names(right),"Missing factor pair")
        s0,s1=(scales or {}).get(name,(1.,1.))
        a,b,c,d=fetch(left,name),fetch(left,companion),fetch(right,name),fetch(right,companion)
        if s0==s1 and np.array_equal(a,c) and np.array_equal(b,d):continue
        family=group(name) if group else "adapters"
        rows.append(dict(layer=name,group=family,scale_before=s0,scale_after=s1,**geometry(a,s0*b,c,s1*d)))
    selected=tuple(gates)
    totals = {}
    for group in sorted({r['group'] for r in rows}):
        rr = [r for r in rows if r['group'] == group]
        totals[group] = dict(changed=len(rr), equivalent=sum((r['effective_zero'] for r in rr)), combined_norm=math.sqrt(sum((r['delta'] ** 2 for r in rr))), top=max(rr, key=lambda r: r['delta'])['layer'])
    gates = []
    for k in sorted(selected):
        if k in selected:

            def transformed(model):
                return 1 / (1 + np.exp(-np.clip(fetch(model,k), -700, 700)))
            change = transformed(right) - transformed(left)
            gates.append(dict(layer=k, mean_abs=float(np.mean(np.abs(change))), max_abs=float(np.max(np.abs(change)))))
    return dict(totals=totals, changed=sorted(rows, key=lambda r: -r['delta']), gates=gates)

__all__ = ['geometry', 'measure']
