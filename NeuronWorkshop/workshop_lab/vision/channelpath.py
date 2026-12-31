"""Fit per-output channel fractions between compatible Conv2d checkpoints.

Only selected convolutions and adjacent affine BatchNorm2d layers in a plain
Sequential container are interpolated. Other layers keep the left values.
Use eval mode and validate the reconstructed graph on fresh inputs.
"""
from __future__ import annotations
import copy
import math
import torch
from torch import nn
from torch.nn import functional as F
from workshop_lab.vision.vision_inputs import check
import workshop_lab.vision.paperfit as fit


def _batchname(net,key):
    if not key:return None
    parent,_,local=key.rpartition(".")
    container=net.get_submodule(parent)
    if type(container)is not nn.Sequential:return None
    names=list(container._modules)
    where=names.index(local)
    if where+1>=len(names):return None
    after=names[where+1]
    obj=container._modules[after]
    if type(obj)is nn.BatchNorm2d and obj.affine and obj.track_running_stats:
        return ".".join(t for t in (parent,after)if t)
    return None


def pair(net):
    """Locate Conv2d layers and adjacent normalizers with frozen running statistics."""
    items={}
    seen=set()
    for k,v in net.named_modules(remove_duplicate=False):
        if not isinstance(v,nn.Conv2d):continue
        check(type(v)is nn.Conv2d and v.padding_mode=="zeros","Choose plain zero-padding Conv2d layers")
        check(id(v.weight)not in seen,"Shared convolutions need a tied edit")
        seen.add(id(v.weight))
        bn_name=_batchname(net,k)
        bn=net.get_submodule(bn_name)if bn_name else None
        if bn is not None:
            check(bn.num_features==v.out_channels and id(bn.weight)not in seen,"Incompatible or shared normalizer")
            seen.add(id(bn.weight))
        items[k]=(v,bn)
    check(items,"No compatible convolutions")
    return items


def folded(c,n):
    """Calculate the effective affine convolution in CPU float64."""
    w=c.weight.detach().cpu().double()
    b=c.bias.detach().cpu().double()if c.bias is not None else w.new_zeros(w.shape[0])
    if n is not None:
        check(not n.training and n.affine and n.track_running_stats,"Use an eval-mode affine normalizer")
        gain=n.weight.detach().cpu().double()/(n.running_var.detach().cpu().double()+n.eps).sqrt()
        w=w*gain[:,None,None,None]
        b=n.bias.detach().cpu().double()+(b-n.running_mean.detach().cpu().double())*gain
    check(torch.isfinite(w).all() and torch.isfinite(b).all(),"Nonfinite convolution")
    return w,b


def put_conv(net,path,op):
    parent,_,key=path.rpartition(".")
    check(bool(key),"Root module has no parent")
    setattr(net.get_submodule(parent),key,op)


def _match(left,right):
    c,n=left
    other,m=right
    check(all(getattr(c,k)==getattr(other,k)for k in
         ("stride","padding","dilation","in_channels","out_channels","groups","kernel_size"))and
         (c.bias is None)==(other.bias is None)and (n is None)==(m is None)
         and (n is None or n.eps==m.eps),"Convolution or normalizer layout changed")


class Mix(nn.Module):
    """Trainable fractions over folded output filters. Clip fractions before finalization."""
    def __init__(self,left,right,initial):
        super().__init__()
        _match(left,right)
        check(math.isfinite(initial)and 0<=initial<=1,"Use an initial fraction in [0, 1]")
        c,n=left
        a,b=folded(c,n)
        p,q=folded(*right)
        self.stride,self.padding,self.dilation,self.groups=c.stride,c.padding,c.dilation,c.groups
        active=(a!=p).flatten(1).any(1)|(b!=q)
        for name,t in (("base",a),("offset",b),("step",p-a),("bias",q-b),("active",active)):
            val=t.to(c.weight)
            check(torch.isfinite(val).all(),"Filter step exceeds model precision")
            self.register_buffer(name,val)
        self.alpha=nn.Parameter(torch.full_like(self.offset,float(initial))*self.active,requires_grad=bool(active.any()))

    def forward(self,x):
        coeff=self.alpha*self.active
        w=self.base+coeff[:,None,None,None]*self.step
        b=self.offset+coeff*self.bias
        return F.conv2d(x,w,b,self.stride,self.padding,self.dilation,self.groups)


def _both(left,right):
    check(not any(x.training for net in (left,right)for x in net.modules()),"Use matching eval models")
    low,high=pair(left),pair(right)
    check(low.keys()==high.keys(),"Architecture mismatch")
    for k in low:
        _match(low[k],high[k])
        check(_batchname(left,k)==_batchname(right,k),"Normalizer names changed")
    return low,high


def construct(left,right,initial):
    """Return a separate network with trainable fractions on changed output filters only."""
    low,high=_both(left,right)
    template=copy.deepcopy(left).requires_grad_(False)
    for k in low:
        op=Mix(low[k],high[k],initial)
        if not k:return op.eval()
        put_conv(template,k,op)
        if low[k][1]is not None:
            put_conv(template,_batchname(left,k),nn.Identity())
    return template.eval()


def layers(net):
    return {k:v for k,v in net.named_modules()if isinstance(v,Mix)}


def gates(net):
    return {k:(v.alpha*v.active).detach().cpu().clone()for k,v in layers(net).items()}


@torch.no_grad()
def reconstruct(left,right,fractions):
    """Write selected channel fractions into a copy of the original architecture."""
    low,high=_both(left,right)
    check(sorted(fractions)==sorted(low),"Gate set changed")
    net=copy.deepcopy(left)
    for k,(c,n)in pair(net).items():
        g=torch.as_tensor(fractions[k]).detach().cpu().double()
        check(g.shape==(c.out_channels,)and torch.isfinite(g).all()and ((g>=0)&(g<=1)).all(),
              "Invalid channel fraction")
        a,b=folded(*low[k])
        p,q=folded(*high[k])
        w=torch.lerp(a,p,g[:,None,None,None])
        z=torch.lerp(b,q,g)
        if n is None:
            c.weight.copy_(w)
            if c.bias is not None:c.bias.copy_(z)
        else:
            std=(n.running_var.detach().cpu().double()+n.eps).sqrt()
            gamma=n.weight.detach().cpu().double().clone()
            rare=((gamma/std).abs()<.001)&(g>0)
            gamma[rare]=std[rare]
            n.weight.copy_(gamma)
            gain=n.weight.detach().cpu().double()/std
            changed=g!=0
            bias=c.bias.detach().cpu().double()if c.bias is not None else torch.zeros_like(gain)
            c.weight[changed.to(c.weight.device)]=(w[changed]/gain[changed,None,None,None]).to(c.weight)
            offset=z+gain*(n.running_mean.detach().cpu().double()-bias)
            n.bias[changed.to(n.bias.device)]=offset[changed].to(n.bias)
        # Restore exact original storage at both endpoints, including the batch norm.
        for index,source in ((g==0,low[k]),(g==1,high[k])):
            for target,ref in zip((c,n),source):
                if target is None:continue
                for name,dst in target.state_dict().items():
                    if dst.ndim:
                        mask=index.to(dst.device)
                        dst[mask]=ref.state_dict()[name].to(dst)[mask]
        u,v=folded(c,n)
        eps=torch.finfo(c.weight.dtype).eps
        check(all(torch.allclose(got,want,rtol=max(2e-5,4*eps),atol=max(1e-6,2*eps))
                  for got,want in ((u,w),(v,z))),"Fold reconstruction mismatch")
    return net.eval()


def cost(raw, labels, o, mask, face, protect):
    main = fit.loss(raw, o, labels, mask, face)
    diff = (raw - labels).abs().amax(1, keepdim=True)
    signal = (mask > 0.44) & (diff > 0.14)
    off = (mask < 0.02) & (diff < 0.03)
    prob = o.sigmoid()
    repaired = raw + prob[:, :1] * (prob[:, 2:] - raw)
    bad = (repaired - raw).abs().amax(1, keepdim=True)
    residual = (repaired - labels).abs().mean(1, keepdim=True)

    def mean(error, region):
        return (error * region).sum() / region.sum().clamp(min=1)
    lost = mean(F.softplus(-o[:, :1] - 0.2), signal)
    outside = mean(F.softplus((bad - 0.095) * 35.0) / 35.0, off)
    residue = mean(F.softplus((residual - 0.135) * 20.0) / 20.0, mask > 0.44)
    return main + protect * lost + 2.8 * outside + 1.4 * residue

__all__ = ['pair', 'folded', 'put_conv', 'Mix', 'construct', 'layers', 'gates', 'reconstruct', 'cost']
