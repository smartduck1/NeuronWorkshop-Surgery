"""Bind pinned image, waveform and array inputs to portable numeric runners.

The assets folder belongs to the caller. Use pin_panel to stamp relative file
references with SHA-256. Files are rechecked on each request. An optional
bounded memory cache skips decoding and preprocessing of unchanged files.
"""
from __future__ import annotations
from collections import OrderedDict
from pathlib import Path
import io
import math

import numpy as np

from .common import (as_int,canonical,check_digest,digest,hashfile,inside,keys,loads,name_ok,
                     number,optional,require,sha)
from .edits import numeric


def pin_panel(root,panel):
    """Resolve relative files once. Refuse to repin a source whose recorded hash changed."""
    from .evaluation import panel_spec
    result=loads(canonical(panel))
    for row in result["cases"]:
        sample=row["input"]
        keys(sample,["asset"],["view","sha256"])
        file=inside(root,sample["asset"])
        token=hashfile(file)
        require(token==sample.get("sha256",token),"Media content changed since it was pinned")
        sample["sha256"]=token
    return panel_spec(result)


def audio(data,settings,view):
    """Decode normalized PCM. Reject implicit clipping, truncation and rate mismatches."""
    keys(settings,["rate"],["mono","resample","pad_to","channel_axis"])
    keys(view,[],["start","end","gain_db"])
    rate=as_int(settings["rate"],"sample rate",1000,384000)
    sf=optional("soundfile","audio")
    with sf.SoundFile(io.BytesIO(data))as f:
        require(1<=f.channels<=16 and 1<=f.frames<=16000000 and
                f.frames*f.channels<=32000000 and 1000<=f.samplerate<=384000,"Audio size or rate outside bounds")
        start=as_int(view.get("start",0),"first source sample",0,f.frames-1)
        end=as_int(view.get("end",f.frames),"last source sample (exclusive)",start+1,f.frames)
        frequency=f.samplerate
        f.seek(start)
        a=f.read(frames=end-start,dtype="float32",always_2d=True)
        require(len(a)==end-start,"Unexpected end of audio")
    mono=settings.get("mono","require")
    if mono=="require":
        require(a.shape[1]==1,"Select an explicit stereo to mono policy")
        a=a[:,0]
    elif mono=="mean":
        a=a.mean(axis=1)
    else:
        a=a[:,as_int(mono,"channel index",0,a.shape[1]-1)]
    if frequency!=rate:
        require(settings.get("resample",False)is True,"Sample rates differ. Choose resampling explicitly.")
        gcd=math.gcd(frequency,rate)
        require(len(a)*rate/frequency<=16000000 and max(rate,frequency)//gcd<=8192,"Resampling outside budget")
        signal=optional("scipy.signal","audio")
        a=signal.resample_poly(a,rate//gcd,frequency//gcd)
    gain=number(view.get("gain_db",0.))
    require(-120<=gain<=60,"Gain outside the supported range")
    a=a*10.**(gain/20.)
    require(np.isfinite(a).all()and np.abs(a).max()<=1.,"Audio would clip. Reduce gain or resample before importing.")
    if "pad_to"in settings:
        size=as_int(settings["pad_to"],"padded samples",len(a),16000000)
        a=np.pad(a,(0,size-len(a)))
    if "channel_axis"in settings:
        a=np.expand_dims(a,as_int(settings["channel_axis"],"channel position",0,1))
    return np.ascontiguousarray(a,dtype=np.float32)


def image(data,settings,view):
    """Apply EXIF orientation then optional crop, explicit resize and channel normalization."""
    keys(settings,["layout","mode"],["size","scale","mean","std","resample","fit"])
    keys(view,[],["crop","flip","turns"])
    layout,mode=settings["layout"],settings["mode"]
    require(layout in ("HWC","CHW","flat","HW")and mode in ("L","RGB","RGBA"),"Specify image layout and color mode")
    require(layout!="HW"or mode=="L","HW requires grayscale")
    image_lib=optional("PIL.Image","vision")
    ops=optional("PIL.ImageOps","vision")
    with image_lib.open(io.BytesIO(data))as raw:
        require(raw.width*raw.height<=32_000_000 and getattr(raw,"n_frames",1)==1,"Use one still image up to 32 MP")
        im=ops.exif_transpose(raw).convert(mode)
    if "crop"in view:
        box=view["crop"]
        require(type(box)is list and len(box)==4,"Crop needs left, top, right and bottom")
        x0,y0,x1,y1=(as_int(k,"pixel boundary")for k in box)
        require(x0<x1<=im.width and y0<y1<=im.height,"Crop outside image")
        im=im.crop(tuple(box))
    if view.get("flip")is not None:
        require(view["flip"]in ("horizontal","vertical"),"Select a flip direction")
        im=(ops.mirror if view["flip"]=="horizontal"else ops.flip)(im)
    turns=as_int(view.get("turns",0),"counterclockwise quarter turns",0,3)
    if turns:im=im.rotate(90*turns,expand=True)
    if "size"in settings:
        size=settings["size"]
        require(type(size)is list and len(size)==2,"Give [width,height]")
        w,h=[as_int(v,"image extent",1,8192)for v in size]
        require(w*h<=16_000_000,"Target size outside budget")
        name=settings.get("resample","bilinear").upper()
        require(name in ("NEAREST","BILINEAR","BICUBIC","LANCZOS"),"Unsupported interpolation")
        filt=getattr(image_lib.Resampling,name)
        kind=settings.get("fit","stretch")
        require(kind in ("stretch","crop","pad"),"Use stretch, crop or pad")
        if kind=="stretch":im=im.resize((w,h),filt)
        elif kind=="crop":im=ops.fit(im,(w,h),method=filt)
        else:im=ops.pad(im,(w,h),method=filt)
    else:
        require("fit"not in settings and "resample"not in settings,"Supply a resize target")
    a=np.asarray(im,np.float32)
    if a.ndim==2:a=a[:,:,None]
    def vec(key,default):
        v=numeric(settings.get(key,default),np.float32)
        require(v.ndim==0 or v.shape==(a.shape[2],),"Supply one value or one per image channel")
        return v
    std=vec("std",1.)
    require(np.all(std>0),"Image standard deviations must be positive")
    a=(a*number(settings.get("scale",1./255.))-vec("mean",0.))/std
    if layout=="CHW":a=a.transpose(2,0,1)
    elif layout=="flat":a=a.reshape(-1)
    elif layout=="HW":a=a[:,:,0]
    require(np.isfinite(a).all(),"Unrepresentable pixel range")
    return np.ascontiguousarray(a,dtype=np.float32)


class Assets:
    """Read immutable inputs under one caller-selected root with bounded LRU reuse."""
    def __init__(self,root,kind,settings,*,max_bytes=64<<20):
        self.root=Path(root).resolve(strict=True)
        require(self.root.is_dir(),"Select an asset directory")
        self.limit=as_int(max_bytes,"media cache bytes")
        self.kind=name_ok(kind)
        require(kind in ("audio","image","array"),"Expected audio, image or array")
        self.settings=loads(canonical(settings))
        self.cache=OrderedDict()
        self.memory=0
        self.hits=0
        self.loads=0

    def read(self,item):
        keys(item,["asset","sha256"],["view"])
        view=item.get("view",{})
        path=inside(self.root,item["asset"])
        with path.open("rb")as f:data=f.read((128<<20)+1)
        require(0<len(data)<=128<<20 and sha(data)==check_digest(item["sha256"]),"Missing, oversized or changed media")
        key=digest([self.kind,self.settings,item["sha256"],view])
        if key in self.cache:
            self.cache.move_to_end(key)
            self.hits+=1
            return self.cache[key].copy()
        if self.kind=="array":
            keys(view)
            keys(self.settings)
            require(data.startswith(b"\x93NUMPY"),"Use one NPY array")
            stream=io.BytesIO(data)
            version=np.lib.format.read_magic(stream)
            require(version in ((1,0),(2,0)),"Use a standard numeric NPY v1 or v2 array")
            header=np.lib.format.read_array_header_1_0 if version==(1,0) else np.lib.format.read_array_header_2_0
            shape,_,dtype=header(stream)
            from .common import shape_ok
            shape_ok(shape)
            require(dtype.kind in "fiu" and math.prod(shape)*dtype.itemsize==len(data)-stream.tell(),
                    "Unexpected array type or size")
            raw=numeric(np.load(io.BytesIO(data),allow_pickle=False))
        else:
            raw=(audio if self.kind=="audio"else image)(data,self.settings,view)
        self.loads+=1
        if raw.nbytes<=self.limit:
            while self.memory+raw.nbytes>self.limit:
                self.memory-=self.cache.popitem(last=False)[1].nbytes
            self.memory+=raw.nbytes
            self.cache[key]=raw.copy()
        return raw

    def reset(self):
        self.cache.clear()
        self.memory=0
        self.hits=self.loads=0


def ctc(logits,*,tokens,blank,separator=None):
    """Greedy CTC. Collapse consecutive runs before removing the blank symbol."""
    scores=numeric(logits,np.float32)
    require(scores.ndim==2 and scores.shape[1]==len(tokens)>=2,"Expected time by token logits")
    blank=as_int(blank,"blank token",0,len(tokens)-1)
    require(type(tokens)is list and all(type(v)is str for v in tokens)
            and all(t or i==blank for i,t in enumerate(tokens)),"Supply the ordered label table")
    require(separator is None or (separator in tokens and tokens[blank]!=separator),"Unknown word separator token")
    prior=None
    kept=[]
    for i in scores.argmax(axis=1).tolist():
        if i!=prior and i!=blank:kept.append(i)
        prior=i
    return "".join(" "if tokens[i]==separator else tokens[i]for i in kept).strip()


class MediaRunner:
    """A content-pinned preprocessing adapter for a built-in runner. No model serving process."""
    def __init__(self,root,kind,settings,runtime,*,decode=None,max_bytes=64<<20,trusted=False):
        from .runners import runner_from_config
        require(type(runtime)is dict and runtime.get("type")in ("dense","onnx","tflite","openvino"),
                "Select a built-in numeric runtime")
        self.runner=runner_from_config(runtime,trusted=trusted)
        self.assets=Assets(root,kind,settings,max_bytes=max_bytes)
        self.decode=loads(canonical(decode))
        if decode is not None:
            keys(decode,["tokens","blank"],["separator"])
            require(runtime.get("task")=="values","CTC needs the frame score output")
        self.identity=digest(["media.v1",self.runner.identity,kind,settings,decode])

    def bind(self,path):
        from .runners import bind,response,_Prepared,batches
        predict=bind(path,self.runner)
        def call(request):
            rows=[]
            for batch in batches(request):
                items=[]
                sizes=set()
                for row in batch:
                    values=self.assets.read(row["input"])
                    sizes.add(values.shape)
                    items.append(dict(id=row["id"],input=values))
                require(len(sizes)==1,"Match input sizes for batching or use batch size one")
                ready=_Prepared(dict(request,items=batch),items)
                result=predict(ready)
                require(result["request"]==ready.token,"Unexpected media response")
                if self.decode is not None:
                    for r in result["rows"]:
                        if r["stop"]=="stop":r["answer"]=ctc(r["answer"],**self.decode)
                rows.extend(result["rows"])
            return response(request,rows)
        return call

    def __call__(self,path,request):
        return self.bind(path)(request)
