"""Mobile text, contour and substrate estimator with immutable epoch witnesses."""
from __future__ import annotations
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

def conv(k, v, s=1):
    return nn.Sequential(nn.Conv2d(k, v, 3, stride=s, padding=1, bias=False), nn.BatchNorm2d(v), nn.ReLU())

class Paper(nn.Module):

    def __init__(self, widths=(8, 16, 24, 40)):
        super().__init__()
        a, b, c, d = widths
        self.widths = tuple(widths)
        self.fine = nn.Sequential(conv(3, a), conv(a, a))
        self.mid = nn.Sequential(conv(a, b, 2), conv(b, b))
        self.wide = nn.Sequential(conv(b, c, 2), conv(c, c))
        self.deep = nn.Sequential(conv(c, d, 2), conv(d, d), conv(d, d))
        self.step3 = nn.Sequential(conv(c + d, c), conv(c, c))
        self.step2 = nn.Sequential(conv(b + c, b), conv(b, b))
        self.step1 = nn.Sequential(conv(a + b, b), conv(b, b))
        self.read = nn.Conv2d(b, 5, 1)

    @staticmethod
    def join(x, y):
        return torch.cat((x, F.interpolate(y, size=x.shape[-2:], mode='nearest')), 1)

    def forward(self, x):
        a = self.fine(x)
        b = self.mid(a)
        c = self.wide(b)
        d = self.deep(c)
        c = self.step3(self.join(c, d))
        b = self.step2(self.join(b, c))
        return self.read(self.step1(self.join(a, b)))

def tensors(t):
    if t.ndim!=4 or not t.numel()or t.shape[-1]!=8:raise ValueError("Expected BHWC pixels, reference RGB and two masks")
    raw = t.permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last).float().mul(1 / 255.0)
    return (raw[:, :3], raw[:, 3:6], raw[:, 6:7], raw[:, 7:8])

def loss(raw, o, target, a, f, extra=0.0):
    cover = (a * 5.0).clamp(0.0, 1.0)
    inside = (f * 2.35).clamp(0.0, 1.0)
    matte, ink, clean = (o[:, :1], o[:, 1:2], o[:, 2:])
    p = matte.sigmoid()
    bce = F.binary_cross_entropy_with_logits(matte, cover)
    cbce = F.binary_cross_entropy_with_logits(ink, inside)
    weighted = 1.0 + cover * 4.0
    gt = clean.sigmoid()
    surface = (weighted * (gt - target).abs()).mean()
    composed = raw + p * (gt - raw)
    blend = (composed - target).abs().mean()
    opacity = F.relu(ink.sigmoid() - p).mean()
    l = bce + 0.62 * cbce + 1.8 * surface + 3.5 * blend + 0.5 * opacity
    if extra:
        difference = (raw - target).abs().mean(1, keepdim=True).detach()
        l += extra * ((difference * F.softplus(-matte) * cover).mean() + 0.19 * ((1 - cover) * F.softplus(matte)).mean())
    return l

@torch.no_grad()
def stats(raw, o, true, a, f):
    p = o.sigmoid()
    alpha = p[:, :1]
    face = p[:, 1:2]
    ink = a > 0.44
    diff = (raw - true).abs().amax(1, keepdim=True)
    signal = ink & (diff > 0.14)
    blank = (a < 0.02) & (diff < 0.03)
    shown = alpha > 0.45
    repaired = raw + alpha * (p[:, 2:] - raw)
    error = (repaired - true).abs().mean(1, keepdim=True)
    damage = (repaired - raw).abs().amax(1, keepdim=True)
    v = [signal, signal & ~shown, blank, blank & shown, blank & (damage > 0.1), ink, ink & (error > 0.17), a > 0.1, (a > 0.1) & shown, shown, (face > 0.55) & (f > 0.28), face > 0.55, f > 0.28, error, diff, damage * blank, alpha * blank]
    return torch.stack([x.sum((1, 2, 3), dtype=torch.float32) for x in v], 1)
KEYS = 'signal lost outside spill moved ink residual cover hit mask face_match face face_expected mae rawmax off_change off_prob'.split()

def area(shape):
    if len(shape)!=2 or not all(type(k)is int and k>0 for k in shape):
        raise ValueError("Supply the image height and width")
    return shape[0]*shape[1]

def summary(data, *, shape=(64,192)):
    """Summarize per-image statistics. Pass the actual spatial shape for custom inputs."""
    data=np.asarray(data)
    if data.ndim!=2 or not len(data)or data.shape[1]!=len(KEYS)or not np.isfinite(data).all()or np.any(data<0):
        raise ValueError("Invalid image statistics")
    n = len(data) * area(shape)
    values = dict(zip(KEYS, data.astype(np.float64).sum(0).tolist()))
    ratio = lambda a, b: values[a] / max(values[b], 1)
    miss = ratio('lost', 'signal')
    drift = ratio('moved', 'outside')
    residual = ratio('residual', 'ink')
    recall = ratio('hit', 'cover')
    prec = ratio('hit', 'mask')
    avg = values['mae'] / n
    return dict(n=len(data), missing=miss, spill=ratio('spill', 'outside'), damage=drift, residual=residual, recall=recall, precision=prec, mae=avg * 255, off_mae=ratio('off_change', 'outside') * 255, objective=3 * avg + miss + residual * 0.38 + 3 * drift + 0.16 * (1 - prec), counts=values)

def batches(x, batch, shuffle):
    order = torch.randperm(len(x)) if shuffle else torch.arange(len(x))
    for ix in order.split(batch):
        yield x[ix]

def normalize(raw):
    return (raw * 2 - 1).contiguous(memory_format=torch.channels_last)

@torch.no_grad()
def evaluate(model, x, d, batch):
    flags={module:module.training for module in model.modules()}
    try:
        model.eval()
        rows = []
        for v in batches(x, batch, False):
            raw, ref, a, f = tensors(v.to(d))
            o = model(normalize(raw)).float()
            rows.append(stats(raw, o, ref, a, f).cpu())
        return torch.cat(rows).numpy()
    finally:
        for module,prior in flags.items():module.training=prior

__all__ = ['conv', 'Paper', 'tensors', 'loss', 'stats', 'area', 'summary', 'batches', 'normalize', 'evaluate']
