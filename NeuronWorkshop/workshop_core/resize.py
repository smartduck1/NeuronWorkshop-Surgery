"""Physical SafeTensors layout changes with byte-exact rollback in an ArchiveProject.

This is for initialized replacement tensors in a caller-specified architecture.
Changing a width generally requires editing more than one tensor and updating
the native model configuration. Verify with the model's actual loader.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import math
import shutil
import struct
import tempfile

import numpy as np

from .common import (as_int,canonical,digest,json_new,keys,load,loads,name_ok,
                     require,sha,sync_file,write_new)
from .edits import Inputs,numeric
from .formats import Safe,open_model
from .model import FLOATS
from .archive import ArchiveProject
from .transplant import Pair,_prepare_map


def _copy_range(src,dst,count):
    while count:
        block=src.read(min(count,4<<20))
        require(block,"Missing input bytes while rebuilding a shard")
        dst.write(block)
        count-=len(block)


def _field(obj,path):
    parts=name_ok(path).split(".")
    for part in parts[:-1]:
        require(type(obj)is dict and part in obj,"Missing configuration section")
        obj=obj[part]
    require(type(obj)is dict and parts[-1]in obj,"Missing architecture dimension")
    return obj,parts[-1]


class _Resized:
    def __init__(self,model,work):
        self.model=model
        require(isinstance(model,Safe),"Growth requires a SafeTensors file or clean model folder")
        self.work=work
        self.updates={}
        self.config={}

    def write(self,key,values):
        old=self.model.slot(key)
        require(key not in self.updates and old.editable and old.kind in FLOATS,
                "Repeated or non-floating replacement")
        values=numeric(values)
        require(values.ndim==len(old.shape),"Dimensions may change, tensor rank must stay fixed")
        slot=replace(old,shape=tuple(values.shape),size=old.size//math.prod(old.shape)*values.size)
        new=slot.encode(values,b"")
        path=self.work/str(len(self.updates))
        write_new(path,new)
        self.updates[key]=(slot,path,sha(new))
        return slot.decode(new)

    def dimension(self,field,old,new):
        require("config.json" in self.model.files and field not in self.config,"Invalid or repeated configuration field")
        as_int(old,"previous width",1)
        as_int(new,"new width",1)
        require(old!=new,"Unchanged architecture dimension")
        self.config[field]=(old,new)

    def _shard(self,key,out):
        items=[(k,s)for k,s in self.model.slots.items()if s.file==key]
        with self.model.files[key].open("rb")as src,out.open("xb")as dst:
            length,=struct.unpack("<Q",src.read(8))
            require(length<=100_000_000,"Unexpected header length")
            before=loads(src.read(length))
            meta={}
            if "__metadata__" in before:
                meta["__metadata__"]=before["__metadata__"]
            pos=0
            items.sort(key=lambda pair:(pair[1].offset,pair[1].size))
            for name,old in items:
                slot=self.updates[name][0]if name in self.updates else old
                meta[name]=dict(dtype=slot.kind,shape=list(slot.shape),data_offsets=[pos,pos+slot.size])
                pos+=slot.size
            header=canonical(meta)
            header+=b" "*(-len(header)%8)
            require(len(header)<=100_000_000,"Result header too large")
            dst.write(struct.pack("<Q",len(header))+header)
            for name,old in items:
                if name in self.updates:
                    slot,stage,_=self.updates[name]
                    with stage.open("rb") as f:
                        _copy_range(f,dst,slot.size)
                else:
                    src.seek(old.offset)
                    _copy_range(src,dst,old.size)
            sync_file(dst)

    def build(self,root):
        require(self.updates,"No structural edits")
        model=self.model
        root.mkdir()
        changed={s.file for s,_,_ in self.updates.values()}
        total=sum((self.updates[k][0] if k in self.updates else s).size for k,s in model.slots.items())
        count=sum(math.prod((self.updates[k][0] if k in self.updates else s).shape)
                  for k,s in model.slots.items())
        for name,src in model.files.items():
            out=root/name
            out.parent.mkdir(parents=True,exist_ok=True)
            if name in changed:
                self._shard(name,out)
            elif name=="config.json" and self.config:
                obj=load(src)
                for field,(old,new)in self.config.items():
                    d,k=_field(obj,field)
                    require(type(d[k])is int and d[k]==old,f"Unexpected width at {field}")
                    d[k]=new
                json_new(out,obj)
            elif name.endswith(".safetensors.index.json"):
                index=load(src)
                metadata=index.setdefault("metadata",{})
                require(type(metadata)is dict,"Invalid shard index metadata")
                metadata["total_size"]=total
                if "total_parameters"in metadata:
                    metadata["total_parameters"]=count
                json_new(out,index)
            else:
                shutil.copyfile(src,out)
        fresh=open_model(root/model.entry)
        require(fresh.slots.keys()==model.slots.keys() and fresh.files.keys()==model.files.keys(),
                "Unintended layout change")
        for k,old in model.slots.items():
            actual=fresh.slot(k,edit=False)
            if k in self.updates:
                want,_,tag=self.updates[k]
                require(sha(fresh.raw(k))==tag,f"Changed bytes for {k}")
            else:
                want=old
                if old.file in changed:
                    require(sha(model.raw(k))==sha(fresh.raw(k)),f"Altered unselected weight {k}")
            require(want.layout()==actual.layout() and actual.file==old.file,"Unexpected rebuilt tensor layout")
        return fresh


def _stage(archive,writer,parent,label,temp_dir):
    require(isinstance(archive,ArchiveProject),"Use a dedicated ArchiveProject for structural changes")
    archive.verify_base()
    with tempfile.TemporaryDirectory(dir=temp_dir,prefix="nw-layout-")as d:
        work=Path(d)
        artifact=archive.model if parent=="base" else archive._materialize(parent,work/"parent")
        model=open_model(artifact.path)
        require(set(artifact.files)==set(model.files),
                "Use a clean data-only folder. Metadata excluded by tensor readers must stay outside it.")
        before=model.snapshot()
        build=_Resized(model,work)
        info=writer(build)
        fresh=build.build(work/"new")
        require(before==model.snapshot(),"Model changed during layout export")
        rev=archive.stage(fresh.path,parent=parent,label=label)
        return dict(parent=parent,revision=rev,tensors=len(build.updates),
                    dimensions={k:list(v)for k,v in build.config.items()},**info)


def stage_resize(archive,tensors,*,dimensions=None,parent="base",
                 label="Native layout change",temp_dir=None):
    """Physically resize initialized, named SafeTensors weights. Supply native config changes explicitly.

    tensors may be a dict or an iterator of (name, array) pairs for streaming.
    dimensions maps a config.json dotted field to (previous, replacement) widths.
    """
    def write(build):
        for k,x in (tensors.items() if isinstance(tensors,dict)else tensors):
            build.write(k,x)
        for field,pair in (dimensions or {}).items():
            build.dimension(field,*pair)
        return {}
    return _stage(archive,write,parent,label,temp_dir)


def stage_growth(archive,donor,plan,*,parent="base",trusted=False,temp_dir=None,source_dir=None):
    """Append actual donor rows and output columns in one or many native blocks.

    Directory plans specify width_field and either count_field or block_count.
    Each block must have the same old and new width. For single-file models,
    configure any external architecture independently.
    """
    root=Path(source_dir or Path.cwd()).resolve(strict=True)
    if isinstance(plan,(str,Path)):
        path=Path(plan)
        root=path.resolve(strict=True).parent
        plan=load(path)
    keys(plan,["pairs"],["label","width_field","count_field","block_count"],label="growth plan")
    pairs=plan["pairs"]
    require(type(pairs)is list and pairs,"Missing growth sites")
    donor_model=open_model(donor,trusted=trusted)
    source=donor_model.snapshot()
    sid=digest(source)
    reader=Inputs(root,trusted=trusted)

    def write(build):
        model=build.model
        if not model.entry:
            require("config.json"in model.files and "width_field"in plan and
                    (("block_count"in plan)!=("count_field"in plan)),
                    "Specify a width and one required block count for a native model directory")
            if "count_field"in plan:
                cfg=load(model.files["config.json"])
                obj,key=_field(cfg,plan["count_field"])
                n=obj[key]
            else:
                n=plan["block_count"]
            require(len(pairs)==as_int(n,"block count",1),"Supply every affected native block")
        else:
            require(not {"width_field","count_field","block_count"}.intersection(plan),
                    "A standalone file contains no architecture config")
        widths=set()
        for site in pairs:
            keys(site,["host","donor","sources"],["alignment","gain"])
            a=Pair(model.read,site["host"])
            b=Pair(donor_model.read,site["donor"])
            align=site.get("alignment")
            if isinstance(align,dict):
                align={k:v if k=="ridge"else reader.read(v,np.float64)for k,v in align.items()}
            outputs=a.graft(b,site["sources"],alignment=_prepare_map(align),gain=site.get("gain",1.))
            for role,key in a.roles.items():
                raw=build.write(key,outputs.pop(key))
                restored=raw.T if role in a.flipped else raw
                old=a.weights[role]
                if role=="down":
                    restored,old=restored.T,old.T
                require(np.array_equal(restored[:a.width],old),"Growth changed an existing channel")
                if role in ("up","gate","down"):
                    new=restored[a.width:]
                    require(np.any(new!=0,axis=1).all(),f"Appended {role} connection is zero after storage")
            widths.add((a.width,a.width+len(site["sources"])))
        if not model.entry:
            require(len(widths)==1,"A shared width field requires the same growth at every layer")
            build.dimension(plan["width_field"],*next(iter(widths)))
        require(source==donor_model.snapshot(),"Donor changed during structural edit")
        reader.verify()
        return dict(donor_id=sid,blocks=len(pairs),widths=[list(x)for x in sorted(widths)])
    return _stage(archive,write,parent,plan.get("label","Append donor channels "+sid[:16]),temp_dir)
