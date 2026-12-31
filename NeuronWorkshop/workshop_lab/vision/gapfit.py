"""Train a tiny insertion-only tagger with independently replayable epochs."""
from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F
from workshop_lab.vision.gapcodec import readset
from workshop_lab.vision.gapcodec import LAST
from workshop_lab.vision.gapcodec import BASE

class Block(nn.Module):

    def __init__(self, n, d):
        super().__init__()
        self.seq = nn.Sequential(nn.Conv1d(n, n, 3, padding=d, dilation=d, bias=False), nn.BatchNorm1d(n), nn.GELU(), nn.Dropout(0.09), nn.Conv1d(n, n, 3, padding=1, bias=False), nn.BatchNorm1d(n))

    def forward(self, x):
        return F.gelu(x + self.seq(x))

class Gap(nn.Module):

    def __init__(self, width=48):
        super().__init__()
        self.width = width
        k = torch.arange(LAST)
        syllable = (k - BASE).clamp_min(0)
        parts = torch.stack([k, (1 + syllable // 588) * (k >= BASE), (1 + syllable // 28 % 21) * (k >= BASE), (1 + syllable % 28) * (k >= BASE)], 1)
        self.register_buffer('parts', parts, persistent=False)
        self.features = nn.ModuleList([nn.Embedding(c, w, padding_idx=0) for c, w in zip((LAST, 20, 22, 29), (12, 8, 6, 6))])
        self.stem = nn.Sequential(nn.Dropout(0.11), nn.Conv1d(32, width, 3, padding=1, bias=False), nn.BatchNorm1d(width), nn.GELU())
        self.blocks = nn.ModuleList([Block(width, p) for p in [1, 1, 2, 4, 1]])
        self.head = nn.Conv1d(width, 1, 1)

    def table(self, x):
        return torch.cat([v(x[:, :, i]) for i, v in enumerate(self.features)], -1)

    def forward(self, codes):
        z = self.table(F.embedding(codes, self.parts))
        x = self.stem(z.transpose(1, 2))
        valid = (codes > 0).to(x.dtype).unsqueeze(1)
        for layer in self.blocks:
            x = layer(x * valid)
        return self.head(x).squeeze(1)

def metric(logits, y, cut=0.0):
    valid = y >= 0
    t = y == 1
    p = (logits > cut) & valid
    tp = int((t & p).sum())
    fp = int((~t & p).sum())
    fn = int((t & ~p).sum())
    return dict(n=len(y), gaps=int(valid.sum()), tp=tp, fp=fp, fn=fn, precision=tp / max(1, tp + fp), recall=tp / max(1, tp + fn), f1=2 * tp / max(1, 2 * tp + fp + fn), exact=int((p == t).all(1).sum()))

def stream(a):
    x, y = readset(a.bank, 'train')
    print('train', len(y), 'gaps', int((y >= 0).sum()), flush=True)
    return (torch.from_numpy(x).to(a.device), torch.from_numpy(y).to(a.device))

@torch.inference_mode()
def infer(net, v, device, batch=128):
    flags={module:module.training for module in net.modules()}
    try:
        net.eval()
        return torch.cat([net(z.to(device)).cpu() for z in torch.from_numpy(v).split(batch)]).numpy()
    finally:
        for module,prior in flags.items():module.training=prior

__all__ = ['Block', 'Gap', 'metric', 'stream', 'infer']
