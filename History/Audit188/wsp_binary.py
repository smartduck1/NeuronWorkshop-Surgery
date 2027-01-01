"""Bounds-checked, read-only streaming census of GGUF and local Strata weight files.

The public entry point is wsp_density.scan(). Keep only a stripe of each tensor in
RAM. Count represented coefficients after unpacking rather than raw storage bytes.
No model inference, downloads, or writes to source models.
"""
from __future__ import annotations

import math
import mmap
import os
import struct
import sys
import hashlib
import io
import json
from dataclasses import dataclass
from typing import Callable
import numpy as np


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def take(f, start, count):
    require(start >= 0 and count >= 0, "negative range")
    f.seek(start)
    data=f.read(count)
    require(len(data)==count, "short tensor range")
    return data


@dataclass(frozen=True)
class Layout:
    name:str
    shape:tuple[int,...]
    offset:int
    size:int
    dtype:str
    source:str
    layer:int|None=None
    expert:int|None=None

    def record(self):
        row=dict(key=self.name, shape=list(self.shape), bytes=self.size, dtype=self.dtype,
                 zero_basis="decoded", source=self.source, ops=[])
        if self.layer is not None:row["layer"]=self.layer
        if self.expert is not None:row["expert"]=self.expert
        return row


def checked_layout(layout,lo,hi):
    names=set()
    last=lo
    for item in sorted(layout,key=lambda x:x.offset):
        require(item.name and item.name not in names, "duplicate or empty tensor name")
        names.add(item.name)
        require(0 < len(item.shape)<=8 and all(isinstance(dim,int) and 0<dim<=(1<<40) for dim in item.shape),
                "invalid dimensions for "+item.name)
        require(item.size>0 and last<=item.offset<=hi-item.size,"overlap or out of bounds for "+item.name)
        last=item.offset+item.size
        yield item


def stream_metrics(f,t:Layout,block:int,size:int,decode:Callable,*,stripe=1<<19,
                   basis="decoded",reader=None):
    """Aggregate exact counts, RMS and energy participation over whole rows.

    Chunk boundaries never split a codec block. Invalid values remain invalid
    and never qualify as dead or exact. Raw matrices have rows on axis zero.
    """
    n=math.prod(t.shape)
    width=math.prod(t.shape[1:])
    rows=t.shape[0]
    require(n%block==0 and t.size==n//block*size, "storage size mismatch for "+t.name)
    row_mode=len(t.shape)>1
    if not row_mode:rows,width=1,n
    step=block//math.gcd(width,block)
    require(rows%step==0 and 0<width*step<=1<<24, "unaligned or excessive row length "+t.name)
    nrows=max(1,stripe//(width*step))*step
    active=invalid=dead=zero_blocks=0
    ss=qq=peak=0.
    exact=t.dtype in ("F32","float32")
    for i in range(0,rows,nrows):
        nr=min(rows-i,nrows)
        raw=take(f,t.offset+i*width//block*size,nr*width//block*size) if reader is None else reader(i,nr)
        x=decode(raw,nr,width)
        require(x.size==nr*width and x.dtype.kind in "fiu","wrong decoder result")
        x=x.reshape(nr,width)
        valid=np.isfinite(x)
        valid_n=int(np.count_nonzero(valid))
        if valid_n!=x.size:
            invalid+=x.size-valid_n
            exact=False
        if row_mode:dead+=int(np.count_nonzero(~np.any(x,axis=1)))
        if block>1:zero_blocks+=int(np.count_nonzero(~np.any(x.reshape(-1,block),axis=1)))
        y=(x if valid_n==x.size else x[valid]).astype(np.float64)
        if not y.size:continue
        active+=int(np.count_nonzero(y))
        peak=max(peak,abs(float(y.min())),abs(float(y.max())))
        if exact and (peak>65504 or not np.array_equal(y,y.astype('f2').astype('f8'))):
            exact=False
        with np.errstate(under="ignore",over="ignore"):
            y*=y
            ss+=float(y.sum())
            y*=y
            qq+=float(y.sum())
    finite=math.isfinite(ss) and math.isfinite(qq)
    out=t.record()
    out.update(elements=n,active=active,invalid=invalid,zero=n-invalid-active,
               density=active/n,energy_fraction=(min(1.,(ss/qq)*ss/n) if qq else 0.) if finite else None,
               rms=math.sqrt(ss/n) if finite else None,peak=peak,dead_channels=dead if row_mode else None,
               axis=0 if row_mode else None,rail=None,exact_fp16=bool(exact),zero_basis=basis)
    if block>1:out.update(block_size=block,zero_blocks=zero_blocks)
    return out


class GGHeader:
    """Skip tokenizer vocabularies without constructing a numpy object per string."""
    scalar_bytes={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
    def __init__(self,f):
        require(sys.byteorder=="little","only little-endian machines are supported")
        self.f=f
        self.pos=0

    def skip(self,n):
        p=self.pos
        self.pos+=n
        require(0<=n and self.pos<=len(self.f),"truncated GGUF header")
        return p

    def u32(self):
        return struct.unpack_from("<I",self.f,self.skip(4))[0]

    def u64(self):
        return struct.unpack_from("<Q",self.f,self.skip(8))[0]

    def string(self):
        n=self.u64()
        require(n<=1<<20,"excessive GGUF field name")
        i=self.skip(n)
        return self.f[i:i+n].decode("utf8")

    def discard(self,typ,count=1,level=0):
        if typ in self.scalar_bytes:
            self.skip(self.scalar_bytes[typ]*count)
        elif typ==8:
            require(count<=(len(self.f)-self.pos)//8,"invalid GGUF string count")
            for _ in range(count):self.skip(self.u64())
        elif typ==9:
            require(level<4 and count<=(len(self.f)-self.pos)//12,"invalid GGUF array")
            for _ in range(count):
                t=self.u32()
                self.discard(t,self.u64(),level+1)
        else:raise ValueError("bad GGUF field type")

    def read(self):
        from gguf import GGML_QUANT_SIZES,GGMLQuantizationType
        require(self.f[:4]==b"GGUF","wrong GGUF magic")
        self.skip(4)
        require(self.u32() in (2,3),"unsupported GGUF version or endianness")
        nt,nk=self.u64(),self.u64()
        require(0<nt<=min(1_000_000,len(self.f)//32) and nk<=min(1_000_000,len(self.f)//12),"bad GGUF counts")
        alignment=32
        keys=set()
        for _ in range(nk):
            name=self.string()
            require(name and name not in keys,"duplicate or empty GGUF metadata name")
            keys.add(name)
            typ=self.u32()
            if name=="general.alignment":
                require(typ==4,"invalid GGUF alignment type")
                alignment=self.u32()
                require(8<=alignment<=1<<20 and not alignment&(alignment-1),"invalid GGUF alignment")
            else:self.discard(typ)
        rel=[]
        for _ in range(nt):
            name=self.string()
            d=self.u32()
            require(1<=d<=4,"bad GGUF rank")
            shape=tuple(reversed([self.u64()for _ in range(d)]))
            q=GGMLQuantizationType(self.u32())
            offset=self.u64()
            require(q in GGML_QUANT_SIZES,"unsupported GGML encoding "+q.name)
            block,size=GGML_QUANT_SIZES[q]
            require(block>0 and shape[-1]%block==0 and offset%alignment==0,"invalid GGUF quantization alignment")
            rel.append((name,shape,offset,math.prod(shape)//block*size,q.name))
        start=(self.pos+alignment-1)//alignment*alignment
        layout=[Layout(k,s,start+o,z,d,"GGUF") for k,s,o,z,d in rel]
        return list(checked_layout(layout,start,len(self.f)))


def gguf_layout(f):
    require(os.fstat(f.fileno()).st_size>=24, "empty GGUF")
    with mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)as mapping:
        return GGHeader(mapping).read()


GG_NATIVE={"Q4_0":40,"IQ4_NL":41,"Q8_0":42,"Q6_K":43}
def gguf_scan(path,fast_kernel=None):
    from gguf import GGML_QUANT_SIZES,GGMLQuantizationType
    from gguf.quants import dequantize
    kernel=load_kernel(fast_kernel) if fast_kernel else None
    with open(path,"rb")as f:
        layout=gguf_layout(f)
        for t in layout:
            q=GGMLQuantizationType[t.dtype]
            block,size=GGML_QUANT_SIZES[q]
            if kernel and t.dtype in GG_NATIVE and len(t.shape)==2 and t.size//t.shape[0]<=16<<20:
                yield kernel(f,t,1.)
                continue
            def decode(raw,n,width,q=q):
                ordinary={'F16':'<f2','F32':'<f4','F64':'<f8','I8':'i1','I16':'<i2','I32':'<i4','I64':'<i8'}
                if q.name in ordinary:return np.frombuffer(raw,ordinary[q.name])
                return dequantize(np.frombuffer(raw,np.uint8).reshape(n,-1),q)
            try:
                yield stream_metrics(f,t,block,size,decode)
            except NotImplementedError as exc:
                yield dict(**t.record(),skipped=str(exc))


# Strata v1.1 / v1.2. S_K superblocks hold 256 values. Gate/up and
# down may have different formats. A directory slot is not an expert id.
SK_BYTES={2:70,3:102,4:134,5:166,6:198,7:70,8:262}
SK_NAME={k:("S2_E8P" if k==7 else f"S{k}_K") for k in SK_BYTES}
SK_NAME[15]="SF4"
SK_ID={v:k for k,v in SK_NAME.items()}
E2M1=np.array([0,.5,1,1.5,2,3,4,6,0,-.5,-1,-1.5,-2,-3,-4,-6],np.float32)
def e4m3(c):
    a=c&127
    if a==127:return 0.
    return (-1 if c&128 else 1)*((a&7)/512 if a<8 else (1+(a&7)/8)*2.**((a>>3)-7))
E4M3=np.array([e4m3(i)for i in range(256)],np.float32)


def strata_header(f):
    import zstandard as zstd
    h=take(f,0,4096)
    require(h[:8]==b'STRATA\0\1' and struct.unpack_from('<H',h,14)[0]==6,"unsupported Strata header")
    require(sys.byteorder=="little","little-endian machine required")
    length=os.fstat(f.fileno()).st_size
    choices=[]
    for pos in (16,32):
        sections=[struct.unpack_from('<QQ32sIIQ',h,pos+64*i) for i in range(6)]
        if [s[3]for s in sections]==list(range(6)) and sections[0][1]>0:
            choices.append(sections)
    require(len(choices)==1,"ambiguous or invalid Strata section map")
    sec=choices[0]
    last=4096
    for start,n,*_ in sorted(sec):
        if not n:continue
        require(last<=start<=length-n,"Strata sections overlap or exceed file")
        last=start+n
    a,n,expected,*_=sec[0]
    require(n<=64<<20,"excessive Strata manifest")
    raw=take(f,a,n)
    require(hashlib.sha256(raw).digest()==expected,"Strata manifest checksum mismatch")
    with zstd.ZstdDecompressor(max_window_size=1<<26).stream_reader(io.BytesIO(raw),read_across_frames=False)as reader:
        data=reader.read((64<<20)+1)
        require(len(data)<=64<<20,"excessive decoded Strata manifest")
    m=json.loads(data)
    require(m.get("format") in {"strata-v1.1","strata-v1.1-vision","strata_v1.2"},"unrecognized manifest version")
    return m,sec


def verify_file(f,sec):
    """Read sequentially once for both artifact and individual section hashes."""
    sha=hashlib.sha256()
    f.seek(0)
    def advance(n,test=None):
        while n:
            buf=f.read(min(4<<20,n))
            require(buf,"unexpected EOF while hashing")
            sha.update(buf)
            if test is not None:test.update(buf)
            n-=len(buf)
    for start,n,expected,k,*_ in sorted(sec):
        if not n:continue
        require(start>=f.tell(),"unordered section")
        advance(start-f.tell())
        ht=hashlib.sha256();advance(n,ht)
        require(ht.digest()==expected,f"Strata section {k} checksum mismatch")
    remaining=os.fstat(f.fileno()).st_size-f.tell()
    require(remaining>=0,"file changed during hashing")
    advance(remaining)
    return sha.hexdigest()


def trunk_layout(m,sec):
    layout=[]
    for k in ("trunk_tensors","dspark_tensors","tensors"):
        if not m.get(k):continue
        sid=3 if k=="tensors" and not sec[1][1] else 1
        start,n=sec[sid][:2]
        for item in m[k]:
            typ=item.get("format",item.get("dtype"))
            typ={"bfloat16":"BF16","float32":"F32","float16":"F16"}.get(typ,typ)
            offset=item["offset"]
            size=item.get("bytes",item.get("nbytes"))
            require(0<=offset<=n-size,"trunk outside section "+item["name"])
            layout.append(Layout(item['name'],tuple(item["shape"]),start+offset,size,typ,"Strata "+k))
    require(layout,"no declared trunk")
    return list(checked_layout(layout,4096,max(start+n for start,n,*_ in sec)))


def expert_layout(f,m,sec,report):
    if not sec[4][1]:return [],{}
    cfg=m.get("config",{}).get("text_config",{})
    if m.get("shard_role")=="mtp_drafter_1L":
        layers=1
        count=m["num_experts"]
        hidden,mid=next(x["shape"] for x in m['trunk_tensors'] if x["name"].endswith("shared_expert.down_proj.weight"))
        gate=next(x for x in m['trunk_tensors'] if x['name'].endswith("mlp.gate.weight"))
        require(gate["shape"]==[count,hidden],"MTP expert dimensions do not agree")
    else:
        layers=m.get("num_physical_layers",cfg.get("num_hidden_layers"))
        count=m.get("num_experts_per_layer",cfg.get("num_experts"))
        hidden=cfg.get("hidden_size")
        mid=cfg.get("moe_intermediate_size",cfg.get("intermediate_size"))
    require(all(isinstance(v,int)and v>0 for v in (layers,count,hidden,mid))and
            layers*count<=2_000_000 and hidden*mid%256==0,"incomplete or invalid expert dimensions")
    a,n,expected,*_=sec[3]
    require(layers*count*32<=n<=1<<27,"bad expert directory size")
    directory=take(f,a,n)
    require(hashlib.sha256(directory).digest()==expected,"expert directory checksum mismatch")
    report.update(layers=layers,experts_per_layer=count,experts=count*layers,expert_directory_extra=n-layers*count*32,
                  hidden=hidden,intermediate=mid,route_top_k=cfg.get("num_experts_per_tok",m.get("top_k")))
    base,span=sec[4][:2]
    entries=[]
    for j,v in enumerate(struct.iter_unpack("<HBBHHQIIII",directory[:layers*count*32])):
        eid,g,d,_,_,start,allocated,down,_,_=v
        require(0<=eid<count and 0<down<allocated and 0<=start<=span-allocated,"bad expert range or index")
        entries.append((start,allocated,j//count,eid,g,d,down))
    require(len({(x[2],x[3])for x in entries})==layers*count,"duplicate expert in physical layer")
    rows=[];scales={};last=0
    scale_count=0;scale_min=math.inf;scale_max=0.
    for start,allocated,layer,eid,g,d,down in sorted(entries):
        require(start>=last,"expert allocation overlap")
        last=start+allocated
        require(g in SK_NAME and d in SK_NAME and (g==15)==(d==15),"unsupported expert encoding")
        pos=base+start
        header=0
        if g==15:
            header=16
            u,v,y,z=struct.unpack("<4f",take(f,pos,16))
            require(all(math.isfinite(s)for s in (u,v,y,z)) and v and z,"invalid SF4 outer scale")
            scales[pos+header]=float(np.float32(u/v))
            scales[pos+down]=float(np.float32(y/z))
        elif m.get("shard_role")!="mtp_drafter_1L":
            # The host divides down-projection inputs by this FP16 vector.
            # It precedes gate/up in both main networks but is absent in MTP.
            header=2*mid
            require(header<down and header<=16<<20,"bad expert smoothing prefix")
            smooth=np.frombuffer(take(f,pos,header),'<f2')
            require(np.isfinite(smooth).all() and (smooth>0).all(),"invalid inverse smoothing scale")
            scale_count+=len(smooth)
            scale_min=min(scale_min,float(smooth.min()))
            scale_max=max(scale_max,float(smooth.max()))
        for code,shape,name,begin,end in ((g,(2*mid,hidden),"gate_up",header,down),(d,(hidden,mid),"down",down,allocated)):
            length=math.prod(shape)*9//16 if code==15 else math.prod(shape)//256*SK_BYTES[code]
            require(begin+length<=end,"expert tensor exceeds allocated length")
            if name=="gate_up":require(begin+length==down,"gate/up does not end at declared down offset")
            key=f"layers.{layer}.experts.{eid}.{name}"
            rows.append(Layout(key,shape,pos+begin,length,SK_NAME[code],"Strata expert",layer,eid))
    if scale_count:report.update(smoothing_count=scale_count,smoothing_min=scale_min,smoothing_max=scale_max)
    return list(checked_layout(rows,base,base+span)),scales


def sk_decode(raw,code,table=None):
    """Reference decode. Keep the affine scale order used by the host kernels."""
    b=np.frombuffer(raw,"u1").reshape(-1,SK_BYTES[code])
    scale=b[:,:2].copy().view("<f2").astype("f")
    step=scale*(b[:,2:6].astype("f")/np.float32(255))
    p=b[:,6:]
    def unpack(data,bits):
        return ((data[:,:,None]>>np.arange(0,8,bits,dtype="u1"))&((1<<bits)-1)).reshape(len(b),-1)
    if code==8:
        x=p.view("i1").astype("f")
    elif code==7:
        require(table is not None,"S2_E8P requires a codebook")
        x=table[p[:,::2]].astype("f").reshape(len(b),-1)
        x*=1.-2.*unpack(p[:,1::2],1).astype("f")
    else:
        lo=2 if code<=3 else 4
        cut=lo*32
        bits=unpack(p[:,:cut],lo)
        if code>lo:bits|=unpack(p[:,cut:],code-lo)<<lo
        x=bits.astype("f")-np.float32((2**code-1)*.5)
    return (x.reshape(-1,4,64)*step[:,:,None]).reshape(-1)


def find_table(f,trunk):
    for t in trunk:
        if t.name=="sq.e8p_tables":
            require(t.dtype=="U8" and t.shape==(256,8) and t.size==2048,"bad E8P table")
            return np.frombuffer(take(f,t.offset,t.size),"u1").reshape(256,8)


def decode_tensor(f,t,table=None,outer=None,kernel=None):
    typ=t.dtype
    if typ in ("BF16","F32","F16"):
        def unpack(raw,*_):
            if typ=="BF16":return (np.frombuffer(raw,"<u2").astype("<u4")<<16).view("<f4")
            return np.frombuffer(raw,"<f4" if typ=="F32" else "<f2")
        return stream_metrics(f,t,1,4 if typ=="F32" else 2,unpack)
    if typ=="Q8_ROW":
        nr,width=t.shape
        require(t.size==nr*(width+4),"bad Q8_ROW shape")
        def fetch(i,n):
            return (take(f,t.offset+4*i,4*n),take(f,t.offset+4*nr+width*i,width*n))
        def unpack(parts,n,w):
            scale=np.frombuffer(parts[0],'<f4')
            return np.frombuffer(parts[1],'i1').reshape(n,w)*scale[:,None]
        return stream_metrics(f,t,width,width+4,unpack,reader=fetch)
    if typ=="SF4":
        nr,width=t.shape
        require(outer is not None and math.isfinite(outer) and width%16==0,"invalid SF4 data")
        if kernel is not None and t.size<=(16<<20):
            return kernel(f,t,outer)
        def fetch(i,n):
            return (take(f,t.offset+width*i//2,width*n//2),take(f,t.offset+width*nr//2+width*i//16,width*n//16))
        def unpack(parts,n,w):
            payload=np.frombuffer(parts[0],"u1")
            scale=E4M3[np.frombuffer(parts[1],"u1")]*np.float32(outer)
            pair=np.stack((payload&15,payload>>4),axis=1)
            return E2M1[pair].reshape(-1,16)*scale[:,None]
        return stream_metrics(f,t,16,9,unpack,reader=fetch)
    if typ in SK_ID:
        code=SK_ID[typ]
        if code==7 and table is None:
            return dict(**t.record(),skipped="supply the matched base codebook via --strata-companion")
        if kernel is not None and code!=7 and len(t.shape)==2 and t.size<=(16<<20):
            return kernel(f,t,1.)
        return stream_metrics(f,t,256,SK_BYTES[code],lambda r,n,w:sk_decode(r,code,table))
    return dict(**t.record(),skipped="unrecognized storage type")


def strata_scan(path,metadata,*,companion=None,fast_kernel=None):
    kernel=load_kernel(fast_kernel) if fast_kernel else None
    with open(path,"rb")as f:
        before=os.fstat(f.fileno())
        m,sec=strata_header(f)
        trunk=trunk_layout(m,sec)
        experts,scales=expert_layout(f,m,sec,metadata)
        table=find_table(f,trunk)
        if table is None and companion and any(t.dtype=="S2_E8P" for t in experts):
            with open(companion,"rb") as g:
                parent,sections=strata_header(g)
                table=find_table(g,trunk_layout(parent,sections))
                require(table is not None,"no codebook in companion")
                metadata["external_table_sha256"]=hashlib.sha256(table.tobytes()).hexdigest()
        metadata.update(format=m['format'],auxiliary_section_bytes=sec[2][1],
                        section_bytes=[s[1]for s in sec],non_weight_bytes=0)
        metadata['sha256']=verify_file(f,sec)
        metadata['sections_verified']=True
        for t in trunk+experts:
            if t.name.startswith("sq.") and t.dtype in ("BIN","U8","I16"):
                metadata['non_weight_bytes']+=t.size
                continue
            yield decode_tensor(f,t,table,scales.get(t.offset),kernel)
        after=os.fstat(f.fileno())
        require(before.st_size==after.st_size and before.st_mtime_ns==after.st_mtime_ns,"file changed during scan")


def load_kernel(path):
    """Optional operator-selected accelerator. Never resolve code relative to an input artifact."""
    import ctypes as c
    from pathlib import Path
    lib=c.CDLL(str(Path(path).resolve(strict=True)))
    require(lib.wsp_moments_version()==2,"wrong WSP kernel ABI")
    counter=c.c_uint64*4
    moments=c.c_double*3
    fn=lib.wsp_moments
    fn.argtypes=[c.c_char_p,c.c_uint64,c.c_int,c.c_uint32,c.c_uint32,c.c_float,c.POINTER(c.c_uint64),c.POINTER(c.c_double)]
    fn.restype=c.c_int
    def native(f,t,outer):
        rows,width=t.shape
        require(0<rows<2**32 and 0<width<2**32 and t.size>0,"wrong native bounds")
        code=GG_NATIVE.get(t.dtype) or SK_ID[t.dtype]
        if code>=40:
            require(t.size%rows==0 and t.size//rows<=16<<20,"unaligned group size")
            step=(16<<20)//(t.size//rows)
        else:
            # SF4 stores scales after payload. Never split that layout here.
            require(t.size<=16<<20,"excessive individual expert")
            step=rows
        n=rows*width
        active=invalid=dead=z=0
        ss=qq=peak=0.
        for start in range(0,rows,step):
            take_rows=min(step,rows-start)
            raw=take(f,t.offset+t.size*start//rows,t.size*take_rows//rows)
            counts=counter()
            sums=moments()
            rc=fn(raw,len(raw),code,take_rows,width,outer,counts,sums)
            require(rc==0,"kernel refused input "+str(rc))
            active+=counts[0];invalid+=counts[1];dead+=counts[2];z+=counts[3]
            ss+=sums[0];qq+=sums[1];peak=max(peak,sums[2])
        require(active+invalid<=n and dead<=rows and all(math.isfinite(s)for s in (ss,qq,peak)),"inconsistent scan")
        return dict(**t.record(),elements=n,active=active,invalid=invalid,zero=n-active-invalid,
                    density=active/n,energy_fraction=min(1.,(ss/qq)*ss/n) if qq else 0.,
                    rms=math.sqrt(ss/n),peak=peak,dead_channels=dead,axis=0,rail=None,exact_fp16=False,
                    block_size=16 if code==15 else 32 if 40<=code<=42 else 256,zero_blocks=z)
    return native
