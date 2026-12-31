"""Local GGUF K-block edits, with a conservative old-grid alternative.

For each touched 256-element block, compare the original bytes, a fixed-grid
update, and new scale fits. Select by squared error against the requested
floating values using the built-in block decoder. This is a local approximation,
not a substitute for training or a whole-model quantization recipe.
"""
from __future__ import annotations
import numpy as np
from .common import require

KQUANTS=("Q2_K","Q3_K","Q4_K","Q5_K","Q6_K")


def _lanes(codes,bits,width):
    """Place consecutive groups at equally spaced bit positions."""
    per=8//bits
    chunks=codes.reshape(len(codes),-1,per,width)
    shifts=(np.arange(per,dtype="u1")*bits).reshape(1,1,-1,1)
    return np.bitwise_or.reduce((chunks&((1<<bits)-1))<<shifts,axis=2).reshape(len(codes),-1)


def _half(values):
    return np.ascontiguousarray(values,dtype="<f2").reshape(len(values),1).view("u1")


def _readhalf(values):
    return np.ascontiguousarray(values).view("<f2").astype("f4").reshape(len(values),1)


def _grid(blocks,bits):
    if bits==2:
        packed=blocks[:,:16]
        return ((packed&15)*_readhalf(blocks[:,80:82]), (packed>>4)*_readhalf(blocks[:,82:84]))
    if bits==3:
        a=blocks[:,96:104]
        b=blocks[:,104:108]
        lo=np.hstack([a&15,a>>4])
        hi=np.hstack([(b>>(2*i))&3 for i in range(4)])
        return ((lo+(hi<<4)).astype("f4")-32)*_readhalf(blocks[:,108:110]),0.0
    if bits in (4,5):
        x,y,z=blocks[:,4:8],blocks[:,8:12],blocks[:,12:16]
        s=np.hstack([x&63,(x>>6)*16+(z&15)])
        m=np.hstack([y&63,(y>>6)*16+(z>>4)])
        return s*_readhalf(blocks[:,:2]),m*_readhalf(blocks[:,2:4])
    return blocks[:,192:208].view("i1")*_readhalf(blocks[:,208:]),0.0


def _codes(x,scale,offset,bits):
    signed=bits in (3,6)
    d=np.asarray(scale,dtype=np.float32)[...,None]
    want=x.reshape(len(x),d.shape[1],-1)+np.asarray(offset)[...,None]
    q=np.divide(want,d,out=np.zeros_like(want,dtype="f4"),where=d!=0)
    zero=2**(bits-1) if signed else 0
    return (np.rint(q).clip(-zero,2**bits-1-zero)+zero).astype("u1").reshape(len(x),-1)


def _pack(q,head,bits):
    if bits==2:
        return np.hstack((head[:,:16],_lanes(q,2,32),head[:,80:84]))
    if bits==3:
        return np.hstack((_lanes(q>>2,1,32),_lanes(q,2,32),head[:,96:110]))
    if bits==4:
        return np.hstack((head[:,:16],_lanes(q,4,32)))
    if bits==5:
        return np.hstack((head[:,:16],_lanes(q>>4,1,32),_lanes(q,4,32)))
    return np.hstack((_lanes(q,4,64),_lanes(q>>4,2,32),head[:,192:210]))


def _subscale(values,max_code):
    step=np.max(np.abs(values),axis=1,keepdims=True)/max_code
    step=step.clip(0,65504).astype("<f2").astype("f4")
    code=np.rint(np.divide(values,step,out=np.zeros_like(values),where=step!=0))
    return step,code.clip(-max_code,max_code)


def _new_grid(x,bits,clip):
    width=32 if bits in (4,5) else 16
    grouped=x.reshape(len(x),-1,width)
    low=np.minimum(grouped.min(-1),0)
    high=np.maximum(grouped.max(-1),0)
    h=np.zeros((len(x),210),dtype="u1")
    if bits in (2,4,5):
        peak=15 if bits==2 else 63
        scale,s=_subscale((high-low)*clip/((1<<bits)-1),peak)
        offset,m=_subscale(-low*clip,peak)
        s,m=s.astype("u1"),m.astype("u1")
        if bits==2:
            h[:,:16]=s|(m<<4)
            h[:,80:82]=_half(scale)
            h[:,82:84]=_half(offset)
        else:
            h[:,:2]=_half(scale)
            h[:,2:4]=_half(offset)
            h[:,4:8]=s[:,:4]|((s[:,4:]>>4)<<6)
            h[:,8:12]=m[:,:4]|((m[:,4:]>>4)<<6)
            h[:,12:16]=(s[:,4:]&15)|(m[:,4:]<<4)
    else:
        z=1<<(bits-1)
        # Choose the sign that puts the larger extreme on the wider half of the codebook.
        step=np.where(high>-low,-np.maximum(high/z,-low/(z-1)),np.maximum(-low/z,high/(z-1)))
        scale,s=_subscale(step*clip,31 if bits==3 else 127)
        if bits==3:
            packed=(s+32).astype("u1")
            h[:,96:104]=_lanes(packed,4,8)
            h[:,104:108]=_lanes(packed>>4,2,4)
            h[:,108:110]=_half(scale)
        else:
            h[:,192:208]=s.astype("i1").view("u1")
            h[:,208:210]=_half(scale)
    return h


def decode(kind,blocks):
    """Decode conventional and K blocks with only NumPy. Input may contain several rows."""
    from .gguf_grids import _unpack
    from .gguf_io import DIMS
    require(kind in KQUANTS+("Q4_0","Q4_1","Q5_0","Q5_1","Q8_0"),"Unknown affine GGUF grid")
    count,width=DIMS[kind]
    a=np.asarray(blocks,dtype="u1").reshape(-1,width)
    bits=int(kind[1])
    if count==32:
        d=_readhalf(a[:,:2])
        if bits==8:return d*a[:,2:].view("i1")
        u=_unpack(a[:,-16:],16,4)
        if bits==5:
            u|=np.unpackbits(a[:,-20:-16],axis=1,bitorder="little")<<4
        if kind.endswith("_1"):return d*u+_readhalf(a[:,2:4])
        return d*(u.astype("f")-(1<<(bits-1)))
    scale,minus=_grid(a,bits)
    if bits==2:q=_unpack(a[:,16:80],32,2)
    elif bits==3:q=_unpack(a[:,32:96],32,2)|(_unpack(a[:,:32],32,1)<<2)
    elif bits==4:q=_unpack(a[:,16:],32,4)
    elif bits==5:q=_unpack(a[:,48:],32,4)|(_unpack(a[:,16:48],32,1)<<4)
    else:q=_unpack(a[:,:128],64,4)|(_unpack(a[:,128:192],32,2)<<4)
    value=q.astype("f").reshape(len(a),scale.shape[1],-1)
    if bits in (3,6):value-=1<<(bits-1)
    value*=scale[:,:,None]
    if isinstance(minus,np.ndarray):value-=minus[:,:,None]
    return value.reshape(-1,256)


def _fresh(kind,x):
    """Construct a candidate grid for 32-value blocks in the source numeric convention."""
    bits=int(kind[1])
    affine=kind.endswith("_1")
    offset=x.min(axis=1,keepdims=True)if affine else np.float32(0)
    if affine:
        d=(x.max(axis=1,keepdims=True)-offset)/((1<<bits)-1)
    elif bits==8:d=np.abs(x).max(axis=1,keepdims=True)/127
    else:
        dominant=x[np.arange(len(x)),np.argmax(np.abs(x),axis=1)][:,None]
        d=dominant/np.float32(-(1<<(bits-1)))
    inv=np.divide(1.,d,out=np.zeros_like(d),where=d!=0)
    code=(x-offset)*inv
    head=[_half(d)]
    if bits==8:
        signed=np.copysign(np.floor(np.abs(code)+.5),code)
        return np.hstack((*head,signed.astype("i1").view("u1")))
    if affine:head.append(_half(offset))
    shift=np.float32((0 if affine else 1<<(bits-1))+.5)
    u=np.trunc(code+shift).clip(0,(1<<bits)-1).astype("u1")
    if bits==5:head.append(np.packbits(u>>4,axis=-1,bitorder="little"))
    return np.hstack((*head,_lanes(u,4,16)))


def fit(kind,target,previous,*,protect=False):
    """Minimize blockwise distortion using real decoded values and preserve unchanged blocks."""
    from .gguf_io import DIMS
    require(kind in KQUANTS,"Unsupported K-block")
    bits=int(kind[1])
    width=DIMS[kind][1]
    x=np.asarray(target,dtype="f4").reshape(-1,256)
    before=np.asarray(previous,dtype="u1").reshape(-1,width)
    require(len(before)==len(x) and np.isfinite(x).all(),"Invalid quantization input")
    out=before.copy()
    def err(raw,y):
        dec=decode(kind,raw).reshape(y.shape)
        d=dec.astype("f8")-y
        return np.einsum("ij,ij->i",d,d)
    for start in range(0,len(x),2048):
        sl=slice(start,start+2048)
        y=x[sl]
        dst=out[sl]
        best=err(dst,y)
        baseline=decode(kind,before[sl]).reshape(y.shape) if protect else None
        for clip in (None,1.,.975,.925):
            grid=before[sl] if clip is None else _new_grid(y,bits,clip)
            q=_codes(y,*_grid(grid,bits),bits)
            trial=_pack(q,grid,bits)
            loss=err(trial,y)
            take=loss<best
            if protect:
                now=decode(kind,trial).reshape(y.shape)
                take &= ~np.any((now!=baseline)&(y==baseline),axis=1)
            dst[take]=trial[take]
            best[take]=loss[take]
    return out


def fit_small(kind,target,previous,*,protect=False):
    """Compare original block, fixed scales, and a fresh conventional grid."""
    from .gguf_io import DIMS
    y=np.asarray(target,dtype="f4").reshape(-1,32)
    require(np.isfinite(y).all(),"Invalid quantization input")
    width=DIMS[kind][1]
    previous=np.asarray(previous,dtype="u1").reshape(-1,width)
    result=previous.copy()
    for start in range(0,len(y),4096):
        s=slice(start,start+4096)
        x=y[s]
        src=previous[s]
        scale=_readhalf(src[:,:2])
        bits=int(kind[1])
        add_min=kind.endswith("_1")
        m=_readhalf(src[:,2:4]) if add_min else 0.0
        center=0 if add_min else (1<<(bits-1))
        q=np.rint(np.divide(x-m,scale,out=np.zeros_like(x),where=scale!=0))
        fixed=src.copy()
        if bits==8:
            fixed[:,2:]=q.clip(-128,127).astype("i1").view("u1")
        else:
            unsigned=(q+center).clip(0,(1<<bits)-1).astype("u1")
            fixed[:,-16:]=_lanes(unsigned,4,16)
            if bits==5:
                fixed[:,-20:-16]=np.packbits(unsigned>>4,axis=-1,bitorder="little")
        old=decode(kind,src).reshape(x.shape)
        best=np.sum((old.astype("f8")-x)**2,axis=1)
        dest=result[s]
        for trial in (fixed,_fresh(kind,x).reshape(-1,width)):
            now=decode(kind,trial).reshape(x.shape)
            err=np.sum((now.astype("f8")-x)**2,axis=1)
            take=err<best
            if protect:
                take &= ~np.any((old==x)&(old!=now),axis=1)
            dest[take]=trial[take]
            best[take]=err[take]
    return result
