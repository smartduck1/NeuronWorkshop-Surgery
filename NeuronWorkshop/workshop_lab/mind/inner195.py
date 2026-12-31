"""A recurrent, differentiable placement path. No text observation, bounding-box code, planner or optimizer inside forward."""
from __future__ import annotations
import torch
import torch.nn.functional as F
from torch import nn

class Inner(nn.Module):

    def __init__(self,center,*,width=None,objects=3,channels=4,output_size=(48,64)):
        super().__init__()
        width=width or center.shape[-1]//4
        self.objects=objects
        self.height,self.width=output_size
        if (min(self.height,self.width)<8 or min(objects,channels,width)<1 or center.shape[-1]!=4*width):
            raise ValueError("Invalid layout or center")
        self.channels=channels
        self.register_buffer('center',center.detach().clone())
        self.intent = nn.Sequential(nn.Linear(4*width, 96, bias=False), nn.LayerNorm(96), nn.SiLU(), nn.Linear(96, width))
        self.place = nn.Linear(width,2*objects)
        self.glance = nn.Sequential(nn.Conv2d(channels,16, 3, padding=1), nn.SiLU(), nn.Conv2d(16, 24, 3, padding=1, stride=2), nn.SiLU(), nn.Conv2d(24, 12, 3, padding=1, stride=2), nn.SiLU(), nn.AdaptiveAvgPool2d((6,8)), nn.Flatten(), nn.Linear(12 * 6 * 8, 80), nn.LayerNorm(80))
        self.reenter = nn.Sequential(nn.Linear(80+objects*2,96), nn.SiLU(), nn.Linear(96, width))
        self.revise = nn.Linear(width,2*objects)
        self.register_buffer('mesh', self.grid())
        self.register_buffer('background', torch.zeros(1,channels,1,1))

    def grid(self):
        y, x = torch.meshgrid((torch.arange(self.height)+.5)*2/self.height - 1, (torch.arange(self.width)+.5)*2/self.width - 1, indexing='ij')
        return torch.stack([x, y], -1).reshape(1,1,self.height,self.width,2)

    def paint(self, contents, position, size):
        n = len(position)
        grid = (self.mesh - position[:, :, None, None, :]) * position.new_tensor([4.0, 3.0]) / size[:, :, None, None, None]
        sample = F.grid_sample(contents.flatten(0, 1), grid.flatten(0, 1), align_corners=False, padding_mode='border', mode='bilinear').view(n,self.objects,self.channels,self.height,self.width)
        alpha = ((1 - grid.abs().amax(-1)) / 0.16).clamp(0.0, 1.0)[:, :, None]
        field = self.background
        for j in range(self.objects):
            field = field + (sample[:, j] - field) * alpha[:, j]
        return field

    @staticmethod
    def cross(mlp, x):
        h=F.normalize(x,dim=-1)
        p=next(mlp.parameters(),None)
        response=mlp(h.to(p) if p is not None else h)
        if not isinstance(response,torch.Tensor)or response.shape!=x.shape or not torch.isfinite(response).all():
            raise ValueError("Shared block must return a finite tensor of equal width")
        return F.normalize(response.to(x),dim=-1)*32

    def forward(self, mlp, language, contents, size, shift, steps=2, mode='live'):
        if mode not in ("live","shuffled","blank") or type(steps)is not int or steps<0 or steps>64:
            raise ValueError("Expected a bounded number of live, shuffled or blank feedback steps")
        if contents.ndim!=5 or contents.shape[:3]!=(len(language),self.objects,self.channels) or not (size>0).all():
            raise ValueError("Invalid contents or scale")
        h = self.intent(F.normalize(language - self.center) * 32)
        q = 0.86 * self.place(self.cross(mlp, h)).tanh().reshape(-1,self.objects,2)
        traversed = []
        history = []
        plans = []
        for i in range(steps + 1):
            plans.append(q)
            field = self.paint(contents, q + shift, size)
            history.append(field)
            if i == steps:
                break
            obs = field if mode == 'live' else field.roll(1, 0) if mode == 'shuffled' else self.background.expand_as(field)
            features = self.glance(obs - self.background)
            write = self.reenter(torch.cat([features, q.flatten(1)], 1))
            traversed.append(write)
            delta = 0.32 * self.revise(self.cross(mlp, write)).tanh().reshape(-1,self.objects,2)
            q = (q + delta).clamp(-1, 1)
        return (torch.stack(plans, 1), history, traversed)

__all__ = ['Inner']
