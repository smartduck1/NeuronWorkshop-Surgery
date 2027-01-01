"""Collect voice features and segment an incoming stream with a recurrent gate."""
from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F

class VoiceGate(nn.Module):

    def __init__(self):
        super().__init__()
        self.filters = nn.Conv1d(1, 258, 256, 64, bias=False)
        self.adapt = nn.Conv1d(1, 1, 7, bias=False)
        self.stages = nn.ModuleList()
        for i, (a, b) in enumerate([(258, 16), (16, 32), (32, 32), (32, 64)]):
            self.stages.append(nn.ModuleList([nn.Conv1d(a, b, 1) if a != b else nn.Identity(), nn.Conv1d(a, a, 5, padding=2, groups=a), nn.Conv1d(a, b, 1), nn.Conv1d(b, b, 1, stride=2 if i < 3 else 1)]))
        self.state = nn.LSTM(64, 64, 2)
        self.end = nn.Conv1d(64, 1, 1)

    def forward(self, x, state=None):
        if x.ndim != 2 or x.shape[-1] != 512:
            raise ValueError('expected 32ms at 16 kHz')
        v = F.pad(x, (96, 96), mode='reflect').unfold(1, 256, 64).double().unbind(-1)
        w = self.filters.weight[:, 0, :].double().unbind(-1)
        acc = x.new_zeros((len(x), 258, len(v[0][0])))
        for row, value in zip(w, v):
            acc = (acc + row[:, None] * value[:, None, :]).float()
        real, imag = acc.chunk(2, 1)
        mag = (real.square() + imag.square()).sqrt()
        v = (mag * 1048576 + 1).log()
        base = self.adapt(F.pad(v.mean(1, keepdim=True), (3, 3), mode='reflect')).mean(-1, keepdim=True)
        h = torch.cat([mag, v - base], 1)
        for skip, depth, point, down in self.stages:
            h = down((skip(h) + point(depth(h).relu())).relu()).relu()
        z, new = self.state(h.permute(2, 0, 1).contiguous(), state)
        return (self.end(z.permute(1, 2, 0).relu()).sigmoid().mean(-1), new)
import collections
import numpy as np

def state_vector(prob, state):
    h, c = state
    return torch.cat([h.transpose(0, 1).flatten(1), c.transpose(0, 1).flatten(1).tanh(), prob], 1)

class VoiceFilter(nn.Sequential):

    def __init__(self):
        super().__init__(nn.Linear(257, 48), nn.SiLU(), nn.Dropout(0.15), nn.Linear(48, 1))

class Segmenter:

    def __init__(self,model,*,path=None,filter=None,threshold=.75,voiced=.55,start=4,stop=15,lead=10,limit=None):
        """Accept any stateful Torch detector that returns a probability and updated state."""
        # The historical Flow model places its detector in layer 19.
        if path is None and hasattr(getattr(model, "model", None), "layers"):
            model = model.model.layers[19]
            if limit is None:
                limit = 750
        source=model.get_submodule(path)if path else model
        self.detector=getattr(source,"detector",source)
        self.filter=filter if filter is not None else getattr(source,"voicefilter",None)
        if not callable(self.detector) or any(type(i)is not int or i<1 for i in (start,stop,lead)) or lead<start:
            raise ValueError("Invalid detector or frame counts")
        if not 0<=threshold<=1 or not 0<=voiced<=1 or (limit is not None and(type(limit)is not int or limit<lead)):
            raise ValueError("Invalid threshold or segment length")
        self.threshold,self.voiced_level=threshold,voiced
        self.head,self.tail,self.pre,self.limit=start,stop,lead,limit
        self.reset()

    def reset(self):
        self.state = None
        self.lead = collections.deque(maxlen=self.pre)
        self.parts = []
        self.voiced = 0
        self.quiet = 0
        self.speaking = False

    @torch.inference_mode()
    def push(self, w):
        w=np.array(w,dtype=np.float32,copy=True)
        if w.ndim!=1 or not w.size or not np.isfinite(w).all():raise ValueError("Supply one finite mono frame")
        x=torch.from_numpy(w)[None]
        if hasattr(self.detector,"parameters"):
            p=next(self.detector.parameters(),None)
            if p is not None:x=x.to(p)
        prob,state=self.detector(x,self.state)
        if prob.numel()!=1 or not 0<=float(prob)<=1:raise ValueError("Invalid voice probability")
        self.state=state
        active=float(prob)>=self.voiced_level
        self.voiced = self.voiced + 1 if active else 0
        self.quiet = 0 if active else self.quiet + 1
        if not self.speaking:
            self.lead.append(w)
            if self.voiced >= self.head and (self.filter is None or float(self.filter(state_vector(prob, self.state)).sigmoid().item()) > self.threshold):
                self.speaking = True
                self.parts = list(self.lead)
                self.lead.clear()
                return ('start', None)
        else:
            self.parts.append(w)
            if self.quiet>=self.tail or (self.limit is not None and len(self.parts)>=self.limit):
                data = np.concatenate(self.parts)
                self.parts = []
                self.speaking = False
                self.voiced = 0
                return ('end', data)
        return (None, None)

    def flush(self):
        """Return the final in-progress utterance at end-of-stream."""
        data=np.concatenate(self.parts) if self.parts else None
        self.reset()
        return data

__all__ = ['VoiceGate', 'state_vector', 'VoiceFilter', 'Segmenter']
