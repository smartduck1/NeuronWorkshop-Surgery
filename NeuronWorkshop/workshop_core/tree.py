"""Use arrays from native frameworks without importing their model code.

This bridge preserves a caller's mapping, list or tuple structure by using it
as the template. Only named numerical tensors go to disk, never Python objects.
It can also exchange dense weights with languages that read SafeTensors.
"""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
import struct
import numpy as np

from .common import (canonical,digest,loads,name_ok,publish_dir,require,sync_file,WorkshopError)
from .formats import open_model
from .history import Project
from .model import KINDS,numpy_kind


def _key(x):
    return name_ok(x).replace("~","~0").replace("/","~1")


def _walk(tree,convert,path=()):
    if isinstance(tree,Mapping):
        data={k:_walk(v,convert,(*path,_key(k)))for k,v in tree.items()}
        if type(tree)is dict:return data
        try:
            out=type(tree)(data)
        except Exception as exc:
            raise WorkshopError("Convert the custom mapping to a dict before using it")from exc
        require(set(out)==set(tree),"Unable to preserve mapping keys")
        return out
    if isinstance(tree,(list,tuple)):
        children=[_walk(v,convert,(*path,str(i)))for i,v in enumerate(tree)]
        if hasattr(tree,"_fields"):
            return type(tree)(*children)
        require(type(tree)in (list,tuple),"Use plain containers")
        return type(tree)(children)
    name="/".join(path) if path else "value"
    require(name!="__metadata__","Reserved tensor name")
    return convert(name,tree)


def flatten(tree):
    """Flatten named array leaves. A slash inside a key becomes ~1 and a tilde becomes ~0."""
    leaves={}
    def take(name,leaf):
        name_ok(name)
        require(name not in leaves,"Repeated leaf")
        leaves[name]=leaf
        return leaf
    _walk(tree,take)
    require(leaves,"The tree contains no tensors")
    return leaves


def _schema(tree):
    def desc(t):
        if isinstance(t,Mapping):return {"mapping":{k:desc(v)for k,v in t.items()}}
        if isinstance(t,(list,tuple)):return {"list"if isinstance(t,list)else "tuple":[desc(x) for x in t]}
        return "leaf"
    return digest(desc(tree))


def _get(value):
    require(hasattr(value,"dtype")and hasattr(value,"shape"),"Supply numerical array leaves")
    if hasattr(value,"detach"):
        t=value.detach().cpu()
        if str(t.dtype)=="torch.bfloat16":
            import torch
            data=t.contiguous().view(torch.uint16).numpy()
            return data,"BF16"
        value=t.numpy()
    if hasattr(value,"numpy"):
        value=value.numpy()
    a=np.asarray(value)
    kind=numpy_kind(a.dtype)
    require(kind in ("F16","F32","F64","BF16","I64","I32","I16","I8","U64","U32","U16","U8","BOOL"),
            "Unsupported leaf type")
    if a.dtype.kind=="f" or kind=="BF16":
        require(np.isfinite(a).all(),"Nonfinite captured value")
    return a.view("<u2")if kind=="BF16"else a,kind


def _float(a,kind):
    return (a.astype("<u4")<<16).view("<f4") if kind=="BF16"else a


def save_tree(tree,output,*,filename="state.safetensors"):
    """Write fresh SafeTensors storage, streaming one numerical leaf at a time.

    output must be a new directory. Returns the weight file path. Retain the
    native architecture and a shape/dtype template to rebuild the parameter tree.
    """
    require(name_ok(filename).endswith(".safetensors") and Path(filename).name==filename and
            "/"not in filename and "\\"not in filename and ":"not in filename,"Use one SafeTensors filename")
    source=flatten(tree)
    fingerprint=_schema(tree)
    header={"__metadata__":{"workshop.tree.v1":fingerprint}}
    cursor=0
    hashes={}
    for name,x in source.items():
        a,kind=_get(x)
        require(np.isfinite(_float(a,kind)).all(),"Nonfinite captured value")
        header[name]=dict(shape=list(a.shape),dtype=kind,data_offsets=[cursor,cursor+a.nbytes])
        cursor+=a.nbytes
        import hashlib
        hashes[name]=hashlib.sha256(a.tobytes(order="C")).digest()
    raw=canonical(header)
    raw+=b" "*(-len(raw)%8)
    require(len(raw)<=100_000_000,"Tree header is too large")
    with publish_dir(output)as d:
        path=d/filename
        with path.open("xb") as f:
            f.write(struct.pack("<Q",len(raw))+raw)
            for name,x in source.items():
                a,kind=_get(x)
                data=a.tobytes(order="C")
                require(header[name]["shape"]==list(a.shape)and header[name]["dtype"]==kind and
                        hashlib.sha256(data).digest()==hashes[name],"Live state changed during capture")
                f.write(data)
            sync_file(f)
        fresh=open_model(path)
        require(flatten(tree).keys()==source.keys() and fingerprint==_schema(tree),"Tree structure changed")
        for name,tag in hashes.items():
            require(hashlib.sha256(fresh.raw(name)).digest()==tag,"Saved state failed verification")
    return Path(output)/filename


def _type(template,model):
    leaves=flatten(template)
    require(set(leaves)==set(model.slots),"Different tensor names in template and checkpoint")
    if model.format=="safetensors":
        with model.path.open("rb")as f:
            n,=struct.unpack("<Q",f.read(8))
            require(n<=100_000_000,"Large SafeTensors header")
            stored=(loads(f.read(n)).get("__metadata__") or {}).get("workshop.tree.v1")
        require(stored is None or stored==_schema(template),"Different nested state structure")
    for key,leaf in leaves.items():
        a,kind=_get(leaf)
        slot=model.slot(key,edit=False)
        require(slot.kind==kind and slot.shape==a.shape,f"Shape or dtype mismatch for {key}")
    return leaves


def _restore(ref,array,kind):
    module=type(ref).__module__.partition(".")[0]
    if module=="torch":
        import torch
        v=torch.from_numpy(array.copy())
        if kind=="BF16":
            v=v.view(torch.bfloat16)
        return v.to(dtype=ref.dtype,device=ref.device)
    if kind=="BF16":array=_float(array,kind)
    if module in ("jax","jaxlib"):
        import jax
        import jax.numpy as jnp
        value=jnp.asarray(array,dtype=ref.dtype)
        require(value.dtype==ref.dtype,"JAX disabled that precision")
        return jax.device_put(value,ref.sharding)
    if module=="tensorflow":
        import tensorflow as tf
        return tf.convert_to_tensor(array,dtype=ref.dtype)
    if module=="mlx":
        import mlx.core as mx
        return mx.array(array,dtype=ref.dtype)
    if module=="keras":
        import keras
        return keras.ops.convert_to_tensor(array,dtype=ref.dtype)
    require(isinstance(ref,(np.ndarray,np.generic)),"Pass a restore callback for custom array types")
    return np.array(array,dtype=ref.dtype,copy=True)


def load_tree(template,source,*,revision="base",restore=None):
    """Return a new nested state. The template is never assigned to or modified.

    source can be a saved weight file or an open Project. A custom restoration
    callback receives (name, reference_leaf, owned_numpy_values).
    """
    if isinstance(source,Project):
        source.verify_base()
        model=source.model
        edits=source.overlay(revision)
    else:
        require(revision=="base","Pass a Project to select a revision")
        model=open_model(source)
        edits={}
    _type(template,model)
    def rebuild(k,ref):
        slot=model.slot(k,edit=False)
        raw=edits[k] if k in edits else model.raw(k)
        a=np.frombuffer(raw,dtype=KINDS[slot.kind]).reshape(slot.shape)
        if restore is not None:
            value=restore(k,ref,_float(a,slot.kind).copy())
        else:
            value=_restore(ref,a,slot.kind)
        stored,kind=_get(value)
        require(kind==slot.kind and stored.shape==slot.shape and stored.tobytes(order="C")==raw,
                f"Reconstruction changed storage for {k}")
        return value
    return _walk(template,rebuild)


def stage_tree(project,tree,*,parent="base",label="Native parameter tree",limits=None):
    """Stage changed floating leaves combined into one reversible native checkpoint."""
    leaves=_type(tree,project.model)
    view=project.overlay(parent)
    edits=[]
    for key,x in leaves.items():
        a,kind=_get(x)
        if a.tobytes(order="C")==view.resolve(key):continue
        project.model.slot(key)
        edits.append(dict(op="set",target=key,value=_float(a,kind).copy()))
    require(edits,"No changed arrays")
    return project.stage(dict(label=label,edits=edits,limits=limits or {}),parent=parent)
