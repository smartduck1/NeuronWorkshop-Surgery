"""Move sparse weight histories between Pocket Workshop and the desktop.

Export walks stored endpoints and pins the original file. Import reconstructs
a new ledger and checks every changed coordinate on every branch before the
directory is visible. Original runtime evidence never transfers as approval.
Fitting and validation fingerprints travel with exported checkpoints.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import struct

import numpy as np

from . import partition, streaming
from .common import (as_int, check_digest, hashfile, json_new, keys, load, name_ok, number,
                     publish_dir, require)
from .history import Project
from .model import FLOATS

MAX_EDITS = 8192
VERSION = "workshop.pocket.v1"
CODES = {"F16": "<e", "F32": "<f", "F64": "<d"}


def _canonical(value, depth=0):
    # Match clients/pocket.js. Numbers have one representation across JavaScript
    # and Python even when JSON serializes exponents differently. Names sort by
    # UTF-16 code unit as in JavaScript. No Unicode normalization of tensor names.
    require(depth<=56,"Deeply nested notebook")
    if type(value) in (int,float):
        return "N"+struct.pack(">d",number(value) or 0.0).hex()
    if type(value) is dict:
        fields=sorted(value,key=lambda x:x.encode("utf-16-be"))
        return "{"+",".join(_canonical(k,depth+1)+":"+_canonical(value[k],depth+1) for k in fields)+"}"
    if type(value) is list:
        return "["+",".join(_canonical(x,depth+1) for x in value)+"]"
    require(value is None or type(value) in (bool,str),"Invalid notebook data")
    return json.dumps(value,ensure_ascii=False)


def fingerprint(payload):
    """Digest a notebook body excluding its digest field. This never authenticates the author."""
    return hashlib.sha256(_canonical(payload).encode("utf8")).hexdigest()


def _file(project):
    model=project.model
    layout=None
    require(model.format in ("safetensors","binary-map","npy"),
            "Pocket needs one SafeTensors, NPY or raw file with a v1 layout. Use carry otherwise.")
    if model.format=="binary-map":
        layout=keys(load(model.path),["format","tensors"])
        require(layout["format"]=="workshop.binary.v1","Use a single-file v1 layout")
        names={keys(x,["file","dtype","shape","offset"])["file"] for x in layout["tensors"].values()}
        require(len(names)==1,"Use a single raw file")
        name=names.pop()
        require(name==Path(name).name and "/"not in name and "\\"not in name,"Use one plain filename")
        source=model.files[name]
    else:
        source=model.path
        require(len(model.files)==1 and source.is_file(),"Choose one file")
        if model.format=="npy":
            with source.open("rb")as stream:
                stream.seek(8)
                start=min(s.offset for s in model.slots.values())
                require(start<=65548 and b"'descr': '<f"in stream.read(start-8),
                        "Save a C-order little-endian NumPy float array first")
    require(source.stat().st_size<2**53,"File too large for Pocket Workshop")
    for item in model.slots.values():
        require(len(item.name.encode("utf-16-be"))<=4096 and len(item.shape)<=32,
                "Unsupported tensor name or rank in Pocket Workshop")
    return source,layout


def check_binding(project,parent,spec):
    """Reject a flattened Pocket recipe on a different file or an already edited branch."""
    keys(spec,["type","source","bytes","map"])
    require(spec["type"]=="workshop.pocket.base.v1" and parent=="base",
            "Pocket recipes apply only to the original file")
    source,layout=_file(project)
    require(layout==spec["map"] and as_int(spec["bytes"],"file length")==source.stat().st_size and
            hashfile(source)==check_digest(spec["source"]),"Wrong Pocket model or weight layout")


def _value(kind,raw):
    if kind=="BF16":
        raw=b"\0\0"+raw
        kind="F32"
    return number(struct.unpack(CODES[kind],raw)[0])


def _represent(kind,x):
    x=number(x)
    try:
        if kind=="BF16":
            bits=int.from_bytes(struct.pack("<f",x),"little")
            bits=(bits+0x7fff+((bits>>16)&1))>>16
            out=bits.to_bytes(2,"little")
        else:
            out=struct.pack(CODES[kind],x)
    except (ValueError,OverflowError,struct.error) as e:
        raise ValueError("Pocket value out of range") from e
    y=_value(kind,out)
    require(y!=0 or math.copysign(1,y)>0,"Signed zero cannot be used as a Pocket edit")
    return out


def _changed(project,before,after,name,source,left):
    slot=project.model.slot(name)
    require(slot.kind in FLOATS,"Only floating point changes are supported")
    width=streaming.geometry(slot)[1]
    old=streaming.chunks(project.overlay(before),name)
    new=streaming.chunks(project.overlay(after),name)
    pos=0
    for x,y in zip(old,new,strict=True):
        require(len(x)==len(y) and len(x)%width==0,"Different storage layout")
        a=np.frombuffer(x,dtype=f"<u{width}")
        b=np.frombuffer(y,dtype=f"<u{width}")
        changed=np.flatnonzero(a!=b)
        require(len(changed)<=left,"Use carry for more than 8,192 changed coordinates in a notebook")
        left-=len(changed)
        for local in changed.tolist():
            flat=pos+local
            index=[int(i) for i in np.unravel_index(flat,slot.shape)] if slot.shape else []
            offset=slot.offset+flat*width
            start=local*width
            current=y[start:start+width]
            value=_value(slot.kind,current)
            require(_represent(slot.kind,value)==current,"Inexact scalar")
            source.seek(offset)
            raw=source.read(width)
            require(len(raw)==width,"Unexpected end of source")
            yield dict(target=name,index=index,op="set",value=value,offset=offset,
                       original=raw.hex(),before=x[start:start+width].hex(),after=current.hex())
        pos+=len(a)


def export_book(project,revision,output=None,*,also=()):
    """Export one branch, optionally with additional tips. Keep the original to resume."""
    source,layout=_file(project)
    project.verify_base()
    ids={"base":0}
    items=[]
    count=0
    with source.open("rb") as f:
        for tip in [revision,*also]:
            for node,entry in project.ledger.path(tip):
                if node in ids:continue
                label=entry["label"]
                require(len(label.encode("utf-16-be"))<=4096,"Label too long for Pocket")
                edits=[]
                for change in entry["changes"]:
                    group=list(_changed(project,entry["parent"],node,change["name"],f,MAX_EDITS-count))
                    count+=len(group)
                    edits.extend(group)
                require(edits,"Cannot transport an empty native checkpoint")
                policy=dict(origin=node,exclude=entry.get("exclude",[]),validation=entry.get("validation",[]),
                            limits=entry.get("limits",{}))
                ids[node]=len(items)+1
                items.append(dict(id=ids[node],parent=ids[entry["parent"]],edits=edits,label=label,policy=policy))
    payload=dict(type=VERSION,source=hashfile(source),bytes=source.stat().st_size,
                 map=layout,nodes=items,head=ids[revision])
    result=dict(payload,digest=fingerprint(payload))
    require(len(json.dumps(result,ensure_ascii=True,indent=2))<64<<20,"Notebook too large. Use carry.")
    project.verify_base()
    if output is not None:json_new(output,result)
    return result


def _step(project,parent,row,source):
    keys(row,["label","parent","id","edits"],["policy"])
    require(type(row["edits"])is list and row["edits"],"Expected a list of edits")
    policy=row.get("policy")
    recipe=dict(label=name_ok(row["label"]),edits=[])
    if "policy"in row:
        keys(policy,["origin","exclude","validation","limits"])
        check_digest(policy["origin"])
        partition.verify(policy)
        for k in ("limits","exclude","validation"):recipe[k]=policy[k]
    seen=set()
    expected={}
    for item in row["edits"]:
        keys(item,["target","index","op","value","offset","original","before","after"])
        name=name_ok(item["target"])
        slot=project.model.slot(name)
        require(slot.kind in FLOATS,"Expected floating-point weights")
        index=item["index"]
        flat=streaming._flat(slot,index)
        width=streaming.geometry(slot)[1]
        offset=slot.offset+flat*width
        require(as_int(item["offset"],"offset")==offset and offset not in seen,"Wrong or duplicate position")
        seen.add(offset)
        source.seek(offset)
        raw=source.read(width)
        require(len(raw)==width and item["original"]==raw.hex(),"Original weight mismatch")
        require(type(item["before"]) is str and len(item["before"])==2*width,"Bad prior weight")
        prior=_value(slot.kind,bytes.fromhex(item["before"]))
        operation=item["op"]
        require(operation in ("set","add","scale"),"Unknown Pocket operation")
        amount=number(item["value"])
        value=amount if operation=="set" else (prior+amount if operation=="add" else prior*amount)
        final=_represent(slot.kind,value)
        require(final.hex()==item["after"] and item["after"]!=item["before"],"Operation cannot reproduce the stored bytes")
        expected[offset]=(item["before"],item["after"])
        recipe["edits"].append(dict(target=name,op="set",slice=index,value=_value(slot.kind,final)))
    revision=project.stage(recipe,parent=parent)
    observed={}
    for name in sorted({item["target"] for item in row["edits"]}):
        for diff in _changed(project,parent,revision,name,source,MAX_EDITS-len(observed)):
            observed[diff["offset"]]=(diff["before"],diff["after"])
    require(observed==expected,"Imported bytes or parent values differ from the notebook")
    return revision


def import_book(model,notebook,history):
    """Replay all branches in a fresh desktop history. Publish nothing on mismatch."""
    book=load(notebook) if isinstance(notebook,(Path,str)) else notebook
    keys(book,["type","source","bytes","map","nodes","head","digest"])
    payload={k:v for k,v in book.items() if k!="digest"}
    require(book["type"]==VERSION and fingerprint(payload)==check_digest(book["digest"]),
            "Wrong notebook version or checksum")
    rows=book["nodes"]
    require(type(rows)is list and len(rows)<=MAX_EDITS,"Invalid history length")
    head=as_int(book["head"],"head",maximum=len(rows))
    refs=["base"]
    count=0
    with publish_dir(history) as tmp:
        project=Project(model,tmp/"new")
        source,layout=_file(project)
        require(book["map"]==layout,"Notebook layout differs")
        require(as_int(book["bytes"],"file length")==source.stat().st_size and
                check_digest(book["source"])==hashfile(source),"Original model differs")
        with source.open("rb")as f:
            for position,row in enumerate(rows,1):
                require(type(row)is dict and as_int(row.get("id"),"checkpoint")==position,
                        "Expected ordered checkpoints")
                parent=as_int(row.get("parent"),"parent",maximum=position-1)
                require(type(row.get("edits"))is list,"List the edits")
                count+=len(row["edits"])
                require(count<=MAX_EDITS,"Notebook contains too many edits")
                refs.append(_step(project,refs[parent],row,f))
        project.verify_base()
        result=dict(type="workshop.pocket.import.v1",notebook=book["digest"],source=book["source"],
                    checkpoints=refs,head=head,revision=refs[head],edits=count,
                    note="Stored changes replayed. Test in the target runtime before approval.")
        json_new(tmp/"pocket.json",result)
        # Only move the newly created, validated ledger inside its private staging directory.
        for name in ("history.json","revisions"):
            (project.root/name).rename(tmp/name)
        project.root.rmdir()
    return result
