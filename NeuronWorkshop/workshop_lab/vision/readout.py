"""Run an image-to-image ONNX model in overlapping tiles and compare reflected predictions.

Inputs are RGB-like HWC pixels in [0, 255]. Choose the graph names, tensor
layout and normalization for the checkpoint. Outputs are per-pixel probabilities.
The second result is the prediction under horizontal reflection, mapped back.
"""
from __future__ import annotations
import math
from pathlib import Path
import numpy as np
from workshop_lab.vision.vision_inputs import check, session


def graph(folder, *, filename="paint.onnx", threads=2, providers=None):
    """Open a local ONNX file or choose a model file within a dedicated folder."""
    from workshop_core.common import inside
    source = Path(folder)
    if source.is_dir():
        source = inside(source,filename)
    return session(source,threads=threads,providers=providers)


def resize(x, w, h):
    """Half-pixel bilinear interpolation without integer wrap or a CV dependency."""
    x = np.asarray(x,dtype=np.float32)
    check(x.ndim in (2,3) and x.size and min(w,h)>0,"Invalid image or target")
    squeeze = x.ndim==2
    if squeeze:
        x=x[:,:,None]
    def axis(n, m):
        z = ((np.arange(m, dtype='f8') + 0.5) * n / m - 0.5).clip(0, n - 1)
        i = np.floor(z).astype(np.intp)
        return (i, np.minimum(n - 1, i + 1), (z - i).astype('f'))
    i, j, k = axis(x.shape[1], w)
    y = x[:, i] + (x[:, j] - x[:, i]) * k[None, :, None]
    i, j, k = axis(x.shape[0], h)
    value = y[i] + (y[j] - y[i]) * k[:, None, None]
    return value[:,:,0] if squeeze else value


def resample(x,w,h):
    """Use OpenCV when available and preserve singleton channel dimensions."""
    try:
        import cv2
    except ImportError:
        return resize(x,w,h)
    x=np.asarray(x,dtype=np.float32)
    if x.ndim==3 and x.shape[-1]>4:
        return resize(x,w,h)
    y=cv2.resize(x,(w,h),interpolation=cv2.INTER_LINEAR)
    return y[...,None] if x.ndim==3 and y.ndim==2 else y


def direct(net,v,*,source=None,output=None,window=None,step=None,layout="NCHW",
           scale=2/255,offset=-1,limit=8192,batch=16):
    """Return two HWC uint8 estimates. Window is (height, width) in graph pixels.

    Choose scale=1/255, offset=0 for [0,1] inputs. With a static batch size,
    pad the last batch using its final tile and discard the padding on readout.
    """
    v=np.asarray(v)
    check(v.ndim==3 and v.size and np.isfinite(v).all()and v.min()>=0 and v.max()<=255,"Invalid HWC image")
    check(layout in ("NCHW","NHWC")and type(batch)is int and batch>0 and type(limit)is int and limit>0,
          "Invalid layout, tile budget or batch size")
    channel_first=layout=="NCHW"
    shape=(None,)*4
    if hasattr(net,"get_inputs"):
        feeds=net.get_inputs()
        check(len(feeds)==1,"Expected one image input")
        source=source or feeds[0].name
        shape=feeds[0].shape
        check(source==feeds[0].name and len(shape)==4,"Image input mismatch")
    source=source or "printed"
    if hasattr(net,"get_outputs"):
        names=[y.name for y in net.get_outputs()]
        if output is None and len(names)==1:output=names[0]
        output=output or "layers"
        check(output in names,"Choose a named probability output")
    output=output or "layers"
    th,tw,depth=(shape[2],shape[3],shape[1])if channel_first else tuple(shape[1:])
    if window is None:window=(th if type(th)is int else 64,tw if type(tw)is int else 192)
    rows,span=window
    step=max(1,3*span//4)if step is None else step
    check(all(type(k)is int and k>0 for k in (rows,span,step)) and step<=span
          and all(type(dim)is not int or dim==chosen for dim,chosen in ((th,rows),(tw,span),(depth,v.shape[2]))),
          "Choose a tile, stride and channels compatible with the graph")
    fixed=shape[0] if type(shape[0])is int else None
    check(fixed is None or fixed>=1,"Invalid batch size")
    h,w=v.shape[:2]
    width=max(1,round(rows*w/h))
    size=max(width,span)
    check(size<=limit,"Image too long at this tile height. Increase limit explicitly")
    side=(size-width)//2
    x=resample(v,width,rows)
    x=np.pad(x,((0,0),(side,size-width-side),(0,0)),mode="edge")
    x=x*np.asarray(scale,dtype="f")+np.asarray(offset,dtype="f")
    check(x.shape==(rows,size,v.shape[2])and np.isfinite(x).all(),"Invalid image normalization")
    starts=np.linspace(0,size-span,math.ceil((size-span)/step)+1).round().astype(int).tolist()
    jobs=[(view,start)for view in range(2)for start in starts]
    n=fixed or batch
    amount=np.zeros((2,size),"f")
    y=None
    fade=(span-step)//2
    for i in range(0,len(jobs),n):
        group=jobs[i:i+n]
        tiles=[x[:,start:start+span,:][:,::-1 if view else 1,:] for view,start in group]
        if fixed:tiles.extend([tiles[-1]]*(n-len(tiles)))
        inp=np.stack(tiles)
        if channel_first:inp=inp.transpose(0,3,1,2).copy()
        out=net.run([output],{source:inp})[0]
        check(out.ndim==4 and len(out)==len(tiles),"Unexpected image output shape")
        if channel_first:out=out.transpose(0,2,3,1)
        check(out.shape[1:3]==(rows,span)and out.shape[-1]and np.isfinite(out).all()
              and out.min()>=0 and out.max()<=1,"Expected same-size finite probabilities")
        if y is None:y=np.zeros((2,rows,size,out.shape[-1]),"f")
        check(out.shape[-1]==y.shape[-1],"Output channel count changed")
        for z,(view,s)in zip(out[:len(group)],group,strict=True):
            mask=np.full((span,),max(1,fade),"f")
            if fade and s:mask[:fade]=np.arange(1,fade+1)
            if fade and s+span<size:mask[-fade:]=np.arange(fade,0,-1)
            y[view,:,s:s+span,:]+=(z[:,::-1]if view else z)*mask[None,:,None]
            amount[view,s:s+span]+=mask
    check(np.all(amount>0),"Uncovered output pixels")
    y/=amount[:,None,:,None]
    return tuple(np.rint(np.clip(resample(z[:,side:side+width,:],w,h),0,1)*255).astype("u1")for z in y)


def attach(f,pair):
    """Append the two raw byte predictions to an open binary stream."""
    for q in pair:
        f.write(np.ascontiguousarray(q).tobytes())


__all__ = ['graph','resize','resample','direct','attach']
