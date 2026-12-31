"""Calibrate an audio likelihood readout on labeled rows and measure its confusion matrix."""
from __future__ import annotations
import torch
import torch.nn.functional as F
from workshop_lab.frontier.scale import solve


def _matrix(z):
    if z.ndim!=2 or z.shape[1]<2 or not len(z)or not z.is_floating_point()or not torch.isfinite(z).all():
        raise ValueError("Expected a finite observation-by-class matrix")


def _labels(z,y,n):
    labels=torch.as_tensor(y,device=z.device)
    if labels.shape!=(len(z),)or labels.dtype not in (torch.int,torch.long)or labels.min()<0 or labels.max()>=n:
        raise ValueError("Choose one valid class per row")
    return labels.long()


def summary(z,y):
    """Count prediction errors per class without assuming a fixed number of audio styles."""
    _matrix(z)
    n=z.shape[1]
    target=_labels(z,y,n)
    pred=z.argmax(1)
    m=torch.bincount((target*n+pred).cpu(),minlength=n*n).reshape(n,n)
    return dict(correct=int((pred==target).sum()),total=len(target),by_style=m.diag().tolist(),
                confusion=m.tolist(),pred=pred.tolist())


def calibrate(A,y=None,*,ridge=8.,classes=None,cyclic=False):
    """Fit from a separate calibration split. Provide real labels.

    Only pass cyclic=True for panels already ordered 0, 1, ..., classes-1,
    repeated. Arbitrarily ordered examples require y.
    """
    _matrix(A)
    n=A.shape[1]if classes is None else classes
    if type(n)is not int or n<2 or len(A)<2:raise ValueError("Need at least two classes and samples")
    if y is None:
        if cyclic is not True or len(A)%n:raise ValueError("Supply labels or an explicit complete cyclic panel")
        y=torch.arange(len(A),device=A.device)%n
    elif cyclic:raise ValueError("Choose explicit labels or cyclic order")
    labels=_labels(A,y,n)
    if len(torch.unique(labels))!=n:raise ValueError("Missing calibration class")
    x=A.float()-A.float().mean(1,keepdim=True)
    mu=x.mean(0)
    sd=x.std(0).clamp(min=1e-5)
    matrix=solve((x-mu)/sd,F.one_hot(labels,n).float(),ridge)
    return dict(mean=mu,sd=sd,matrix=matrix.contiguous())


def corrected(z,cal):
    z=z.float()
    return (z-z.mean(-1,keepdim=True)-cal['mean'].to(z))/cal['sd'].to(z)@cal['matrix'].to(z)


__all__=['summary','calibrate','corrected']
