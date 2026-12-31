"""Model contracts, edge tests, grouped uncertainty and regression diagnostics."""
from __future__ import annotations
import numpy as np
import onnx
from onnx import numpy_helper as nh
from workshop_lab.speech.confirm import io_spec
from workshop_lab.speech.confirm import require
from workshop_lab.speech.confirm import session
from workshop_lab.speech.history import sha
from workshop_lab.speech.confirm import predict

def summary(delta):
    raw = np.asarray(delta)
    if raw.ndim!=1 or not np.isin(raw,[-1,0,1]).all():raise ValueError('Expected one loss, tie or gain per example')
    raw=raw.astype(np.int64)
    if not len(raw):
        raise ValueError('Empty comparison')
    return dict(n=len(raw), fixed=int((raw > 0).sum()), lost=int((raw < 0).sum()), net=int(raw.sum()), points=100 * float(raw.mean()))

def ci(d, clusters, seed=185, repeats=2000):
    d=np.asarray(d,dtype="d")
    if not (d.ndim==1 and d.size and np.isfinite(d).all()and np.asarray(clusters).shape==d.shape and type(repeats)is int and repeats>=2):
        raise ValueError('Choose finite matched results, cluster labels and two or more replicates')
    _, ix = np.unique(np.asarray(clusters), return_inverse=True)
    totals = np.bincount(ix, weights=np.asarray(d, dtype='d'))
    sizes = np.bincount(ix)
    rng = np.random.default_rng(seed)
    values = []
    for i in range(0, repeats, 100):
        sample = rng.integers(0, len(sizes), size=(min(100, repeats - i), len(sizes)))
        values.extend((100 * totals[sample].sum(1) / sizes[sample].sum(1)).tolist())
    return [float(v) for v in np.quantile(values, [0.025, 0.975])]

def discrimination(p, y, base, record, suite=None, tag=None, *, watch=()):
    p,base,y=np.asarray(p),np.asarray(base),np.asarray(y)
    record=list(record)
    if not (p.ndim==2 and p.size and p.shape==base.shape and p.shape[1]>=2 and y.shape==(len(p),)
        and y.dtype.kind in 'iu'and y.min()>=0 and y.max()<p.shape[1] and len(record)==len(p)
        and all(np.isfinite(a).all()and a.min()>=0 and np.allclose(a.sum(axis=1),1,atol=1e-5,rtol=0)for a in (p,base))):
        raise ValueError('Expected corresponding probability matrices, valid labels and metadata')
    pred = p.argmax(1)
    old = base.argmax(1)
    diff = (pred == y).astype(int) - (old == y).astype(int)
    val = p.max(1)
    info = summary(diff)
    info.update(correct=int((pred == y).sum()), changed=int((pred != old).sum()), accuracy=float((pred == y).mean()), nll=float(-np.log(p[np.arange(len(y)), y].clip(min=1e-15)).mean()), mean_confidence=float(val.mean()), confident_losses=int(((diff < 0) & (base.max(1) > 0.9)).sum()), confident_errors=int(((pred != y) & (val > 0.9)).sum()))
    bins = np.minimum(9, (val * 10).astype(int))
    info['ece10'] = sum((abs(float(((pred == y) - val)[bins == i].sum())) for i in range(10))) / len(y)
    if len(watch):
        take=np.isin(y,watch)
        info['watch_correct']=int((pred[take]==y[take]).sum())
        info['watch_rows']=int(take.sum())
    info['macro_accuracy'] = float(np.mean([np.mean(pred[y == i] == i) for i in np.unique(y)]))
    info['paired_ci'] = ci(diff, [r['group'] for r in record])
    for field in ('source', 'view', 'language'):
        values = np.array([r['accept'][0] if field == 'language' else r[field] for r in record])
        groups = {}
        for valkey in sorted(set(values)):
            mask = values == valkey
            groups[valkey] = {**summary(diff[mask]), 'correct': int((pred[mask] == y[mask]).sum()), 'base': int((old[mask] == y[mask]).sum())}
        info[field] = groups
    info['alerts'] = [dict(group=field, key=str(k), **v) for field in ('source', 'view', 'language') for k, v in info[field].items() if v['net'] < 0]
    return info

def health(raw,reference,*,width=None,require_reversal=False,**options):
    model = onnx.load_model_from_string(raw)
    onnx.checker.check_model(model, full_check=True)
    net = session(raw)
    require('Interface changed', io_spec(net) == io_spec(reference))
    for key in ("langs","classes","labels"):
        require("Label metadata changed",net.get_modelmeta().custom_metadata_map.get(key)==reference.get_modelmeta().custom_metadata_map.get(key))
    if width is None:
        widths=[v.shape[1]for v in net.get_inputs()if len(v.shape)==3]
        width=widths[0] if len(widths)==1 else None
    require("Supply feature width",type(width)is int and width>0)
    for v in model.graph.initializer:
        if v.data_location == onnx.TensorProto.EXTERNAL:
            raise ValueError('External weights')
        a = nh.to_array(v)
        if a.dtype.kind == 'f' and (not np.isfinite(a).all()):
            raise ValueError('Nonfinite tensor ' + v.name)
    rng = np.random.default_rng(848)
    x = rng.normal(size=(1, width, 19)).astype('f')
    pad = rng.normal(size=(1, width, 21)).astype('f')

    def infer(x, n):
        return predict(net,x,valid=n,**options)
    p = infer(x, 19)
    require('Bad output', p.ndim==1 and len(p)>1 and np.isfinite(p).all() and (p.min() >= 0) and (abs(p.sum() - 1.0) < 1e-05))
    repeat = float(np.max(abs(infer(x, 19) - p)))
    mask = float(np.max(abs(infer(np.concatenate([x, pad], 2), 19) - p)))
    invariant = float(np.max(abs(infer(x[:, :, ::-1].copy(), 19) - p)))
    one = infer(x[:, :, :1], 1)
    require('Invalid one-frame prediction', np.isfinite(one).all() and abs(one.sum() - 1) < 1e-05)
    require('Padding, determinism or order invariant failed', max(mask, invariant if require_reversal else 0., repeat) < 5e-05)

    def invalid(n):
        try:
            q = infer(x, n)
        except Exception:
            return 'rejected'
        if not np.isfinite(q).all():
            return 'nonfinite'
        return 'uniform' if np.allclose(q, 1 / len(p), atol=1e-07, rtol=0) else 'accepted'
    zero, large = (invalid(0), invalid(20))
    return dict(mask_error=mask, reverse_error=invariant, repeat_error=repeat, zero_length=zero, oversize_length=large, size=len(raw), nodes=len(model.graph.node), checked=True, sha256=sha(raw))

__all__ = ['summary', 'ci', 'discrimination', 'health']
