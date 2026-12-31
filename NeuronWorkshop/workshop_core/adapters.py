"""Import ordinary PEFT or Workshop low-rank adapters without an inference runtime."""
from __future__ import annotations

from pathlib import Path
import re
import struct
import numpy as np

from .common import (as_int, check_digest, digest, hashfile, keys, loads, name_ok, number, require)
from .formats import open_model

SUFFIXES=[
    (".lora_A.weight",".lora_B.weight"),
    (".lora_A.default.weight",".lora_B.default.weight"),
    (".lora_A",".lora_B"),("_a.weight","_b.weight")
]


def _split(keys_in_file):
    by_module={}
    other=set(keys_in_file)
    for k in sorted(keys_in_file):
        for a,b in SUFFIXES:
            if k.endswith(a):
                name=name_ok(k[:-len(a)])
                require(name not in by_module and name+b in keys_in_file,
                        f"Missing or ambiguous adapter pair {name}")
                by_module[name]=(k,name+b)
                other.difference_update([k,name+b])
                break
    require(not other,"Unsupported extra or unpaired adapter tensors: "+", ".join(sorted(other)[:4]))
    require(by_module,"No low-rank factors found")
    return by_module


def _pattern(patterns,target,default,used):
    options=[]
    for k,value in patterns.items():
        name_ok(k)
        require(re.fullmatch(r"[A-Za-z0-9_.-]+",k),"Only literal module suffix patterns are supported")
        if target==k or target.endswith("."+k):
            options.append((k,value))
    require(len(options)<=1,f"Ambiguous pattern for {target}")
    if options:
        used.add(options[0][0])
        return options[0][1]
    return default


def _metadata(path):
    if path.suffix.lower()!=".safetensors":
        return {}
    with path.open("rb") as f:
        size=struct.unpack("<Q",f.read(8))[0]
        require(size<=100_000_000,"Unsupported adapter header")
        return loads(f.read(size)).get("__metadata__") or {}


def lora_recipe(base,adapter,*,strength=1.0,targets=None,scale=None):
    """Return a regular plan, its source directory, and an exact factor-to-weight table.

    Pass the PEFT folder to honor adapter_config.json. For a standalone paired
    file with no WSP scales, specify the forward multiplier explicitly.
    """
    if isinstance(base,(str,Path)):
        base=open_model(base)
    path=Path(adapter).absolute()
    from . import absorb
    if absorb.directory(path) is not None:
        return absorb.recipe(base,path,strength=strength,targets=targets,scale=scale)
    model=open_model(path)
    factor_sha=hashfile(path)
    meta=_metadata(path)
    pairs=_split(model.slots)
    scales=loads(meta["wsp_scales"]) if "wsp_scales" in meta else None
    if scales is not None:
        require(type(scales) is dict and set(scales)==set(pairs),"Incomplete per-module WSP scales")
    require(sum(i is not None for i in (scales,scale))==1,
            "Specify exactly one scaling source. Use a PEFT folder, WSP metadata, or an explicit scale.")
    strength=number(strength,"strength")
    if targets is not None:
        require(isinstance(targets,dict) and set(targets)==set(pairs),"Provide a complete adapter target map")
    report=[]
    edits=[]
    dests=set()
    for name,(ka,kb) in pairs.items():
        a,b=model.slot(ka),model.slot(kb)
        require(len(a.shape)==len(b.shape)==2 and a.shape[0]==b.shape[1]>0,
                "Use paired 2-D linear LoRA factors")
        rank=a.shape[0]
        transpose=False
        mul=number(scale if scales is None else scales[name],"forward scale")
        if targets is not None:
            spec=targets[name]
            if isinstance(spec,str):
                dest=spec
            else:
                keys(spec,["target"],["transpose"])
                dest=spec["target"]
                transpose=spec.get("transpose",transpose)
                require(type(transpose)is bool,"Invalid transpose")
        else:
            # Do not guess by shape or choose the first matching suffix.
            variants={name,name.removeprefix("base_model.model."),name.removeprefix("base_model.")}
            matches=set(base.slots)&{k+tail for k in variants for tail in (".weight",".qweight","")}
            require(len(matches)==1,f"Map the destination explicitly for {name}")
            dest=matches.pop()
        target=base.slot(name_ok(dest))
        require(target.editable,'Adapter target is not editable '+dest)
        explicit=targets is not None and type(targets[name])is dict and "transpose" in targets[name]
        if getattr(target,"input_first",False) and not explicit:transpose=not transpose
        require(dest not in dests,"Two adapters map to the same tensor")
        dests.add(dest)
        dims=(b.shape[0],a.shape[1])
        require(target.shape==(dims[::-1] if transpose else dims),f"LoRA shape or orientation mismatch for {dest}")
        # The source file is pinned once through Inputs. The revision contains stored bytes.
        edits.append(dict(target=dest,op="low_rank",A=dict(file=path.name,key=ka,sha256=factor_sha),
                          B=dict(file=path.name,key=kb,sha256=factor_sha),scale=mul*strength,transpose=transpose))
        report.append(dict(source=name,target=dest,rank=rank,scale=mul*strength,transpose=transpose))
    return dict(label="low-rank adapter "+factor_sha,edits=edits),path.parent,report


def stage_lora(project,adapter,*,parent="base",limits=None,preview=False,expect=None,**settings):
    """Preview or stage a complete static adapter. A staged revision no longer needs the source."""
    from . import absorb
    from .edits import edits_by_tensor
    require(type(preview)is bool,"Expected a boolean preview flag")
    if absorb.directory(adapter)is not None:
        recipe,folder,info,verify=absorb.prepare(project,adapter,parent=parent,**settings)
    else:
        project.overlay(parent)
        recipe,folder,details=lora_recipe(project.model,adapter,**settings)
        info=dict(family="paired",targets=details,changes=len(details),identities=0,parent=parent,
                  factors_sha256=recipe["label"].split()[-1])
        verify=None
    if limits is not None:recipe["limits"]=limits
    if recipe["edits"]:edits_by_tensor(recipe)
    info["plan_sha256"]=digest(dict(base=project.base_id,details=info,recipe=recipe))
    if expect is not None:
        require(check_digest(expect)==info["plan_sha256"],"Adapter or target settings changed. Review the mapping again.")
    if preview:return dict(info,preview=True)
    require(recipe["edits"],"This adapter is the identity on the selected checkpoint")
    rev=project.stage(recipe,source_dir=folder,parent=parent,validate=verify)
    metrics={change["name"]:change["metrics"] for change in project.ledger.read(rev)["changes"]}
    return dict(info,revision=rev,storage=metrics)


def from_state(project,state,*,parent="base",targets=None,label="model state",limits=None):
    """Capture finished dense values from a live model or a state mapping without saving Python objects."""
    weights=state.state_dict() if hasattr(state,"state_dict") else state
    if targets is None:
        chosen=[name for name,s in project.model.slots.items() if s.editable]
    else:
        require(isinstance(targets,(list,tuple))and targets and len(set(targets))==len(targets),
                "Invalid targets")
        chosen=targets
    require(set(chosen)<=set(weights),"Missing requested parameters")
    changes=[]
    overlay=project.overlay(parent)
    for name in chosen:
        slot=project.model.slot(name)
        value=weights[name]
        if hasattr(value,"detach"):
            value=value.detach().cpu()
            require(value.is_floating_point(),"Provide a floating tensor")
            if str(value.dtype)=="torch.bfloat16":
                value=value.float()
            value=value.numpy()
        val=np.asarray(value)
        require(val.dtype.kind=="f" and val.shape==slot.shape and np.isfinite(val).all(),
                f"Invalid live value for {name}")
        if not np.array_equal(slot.decode(overlay.resolve(name)),val):
            changes.append(dict(op="set",target=name,value=val.copy()))
    require(changes,"No live changes for the selected tensors")
    return project.stage(dict(label=label,edits=changes,limits={}if limits is None else limits),parent=parent)


def low_rank_difference(before,after,rank):
    """Compact a dense edit, reporting the discarded energy before any proposed bake."""
    a,b=(np.asarray(x,np.float64)for x in (before,after))
    require(a.shape==b.shape and a.ndim==2 and np.isfinite(a).all() and np.isfinite(b).all(),
            "Expected two finite aligned matrices")
    as_int(rank,"rank",1,min(a.shape))
    u,s,v=np.linalg.svd(b-a,full_matrices=False)
    require(s[0]>0,"No change to compress")
    root=np.sqrt(s[:rank])
    return dict(B=u[:,:rank]*root,A=v[:rank]*root[:,None],
                energy_lost=float((s[rank:]@s[rank:])/(s@s)))


def _array(t):
    """Return ordinary numeric data, detaching framework tensors if necessary."""
    if hasattr(t, "detach"):
        t=t.detach().cpu()
        if str(t.dtype)=="torch.bfloat16": t=t.float()
        t=t.numpy()
    v=np.asarray(t)
    if str(v.dtype)=="bfloat16":v=v.astype(np.float32)
    require(v.dtype.kind in "fuib" and np.isfinite(v).all(),"Use dense, finite real state values")
    return v


def capture_edit(project,before,after,*,parent="base",names=None,label="live changes",limits=None,
                 tolerance=0.0,validate=None,exclude=None,validation=None):
    """Stage all differences between two live states against the original parent.

    Use a detached copy for before. Both states must expose the same named
    tensors. names maps live names to stored names. Every changed tensor
    must be a writable float. The original values of all mapped, editable
    parameters must match the stored parent. Verify stored values within a
    chosen absolute tolerance before writing a checkpoint. Changes to graph
    topology, non-floating buffers or aliases require a structural project.
    """
    from collections.abc import Mapping
    a=before.state_dict() if hasattr(before,"state_dict")else before
    b=after.state_dict() if hasattr(after,"state_dict")else after
    require(isinstance(a,Mapping)and isinstance(b,Mapping)and set(a)==set(b)and a,
            "State keys differ. For structural changes use an archive project")
    if names is None:names={}
    require(isinstance(names,dict)and names.keys()<=a.keys(),"Unexpected mapped key")
    require(number(tolerance)>=0,"Use a nonnegative storage tolerance")
    mapping={name_ok(k):name_ok(names.get(k,k))for k in a}
    require(len(set(mapping.values()))==len(mapping),"Ambiguous state mapping")
    overlay=project.overlay(parent)
    wanted={}
    for key,name in mapping.items():
        old,new=_array(a[key]),_array(b[key])
        require(old.shape==new.shape and old.dtype==new.dtype,"Live layout changed for "+key)
        changed=not np.array_equal(old,new)
        slot=project.model.slots.get(name)
        if slot is None or not slot.editable or old.dtype.kind!="f":
            require(not changed,"Unmapped or locked live change at "+key)
            continue
        require(old.shape==slot.shape and np.array_equal(old,slot.decode(overlay.resolve(name))),
                "Live baseline differs from parent at "+key)
        if changed:wanted[name]=new.copy()
    require(wanted,"No live changes. Save a separate baseline before editing")
    recipe=dict(label=label,limits={}if limits is None else limits,
                binding=dict(base=project.base_id,parent=parent,weights=project.logical_id(parent)),
                edits=[dict(op="set",target=k,value=v)for k,v in wanted.items()])
    if exclude is not None:recipe["exclude"]=exclude
    if validation is not None:recipe["validation"]=validation

    def check(view):
        require(set(view.names)==set(wanted),"Some changes vanished in storage")
        for k,expected in wanted.items():
            actual=view.read(k)
            require(np.allclose(actual,expected,atol=tolerance,rtol=0),
                    "Stored values exceeded capture tolerance at "+k)
        return validate(view) if validate is not None else True
    return project.stage(recipe,parent=parent,validate=check)
