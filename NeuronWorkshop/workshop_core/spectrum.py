"""Design shape-aware gate ramps and singular-band updates to dense or factorized weights.

Use prepare to obtain a set of matched switch groups, or stage to test one
checkpoint. A two-factor edit acts on the spectrum of B @ A without forming
that large matrix. Scaling B alone according to its own singular values would
change the operation when the same factors are expressed in a new basis.
"""
from __future__ import annotations

from pathlib import Path
import math
import tempfile
import numpy as np

from .common import as_int,keys,require,number,name_ok,load,hashfile,json_new,publish_dir
from .edits import numeric


def band(matrix,rank,gain,*,right=None,start=0,tie_tolerance=1.e-6):
    """Compute L and R such that (matrix + L @ R) changes only the named band.

    Pass right=A and matrix=B to act on B @ A. Return factors for the edit
    of B itself. Zero gains and unresolved cuts through degenerate singular
    values are refused. start is the zero-based index in descending order.
    """
    a=numeric(matrix,np.float64)
    require(a.ndim==2 and min(a.shape)>0,"Use a matrix target")
    n=as_int(rank,"rank",1,min(a.shape))
    i=as_int(start,"first index",0,min(a.shape)-n)
    strength=number(gain)
    require(0<strength and strength!=1,"Choose a positive gain different from one")
    atol=number(tie_tolerance)
    require(0<=atol<1,"Use a relative tie tolerance below one")
    if right is None:
        u,s,_=np.linalg.svd(a,full_matrices=False)
    else:
        b=numeric(right,np.float64)
        require(b.ndim==2 and a.shape[1]==b.shape[0] and min(b.shape)>0,"Expected B [out, rank] and A [rank, in]")
        q,r=np.linalg.qr(a,mode="reduced")
        _,t=np.linalg.qr(b.T,mode="reduced")
        u,s,_=np.linalg.svd(r@t.T,full_matrices=False)
        u=q@u
    require(i+n<=len(s) and np.isfinite(s).all() and
            s[i+n-1]>s[0]*np.finfo(float).eps*max(a.shape),
            "The selected band exceeds the numerical rank")
    for edge in (i,i+n):
        if 0<edge<len(s):
            require(s[edge-1]-s[edge]>atol*s[edge-1],
                "Do not split nearly equal singular values. Include the entire tied band.")
    left=u[:,i:i+n]
    correction=(strength-1.)*(left.T@a)
    require(np.isfinite(correction).all(),"Proposed update is outside numeric range")
    power=float(np.square(s[i:i+n]/s[0]).sum()/np.square(s/s[0]).sum())
    meta=dict(start=i,rank=n,gain=strength,energy_fraction=power,
              largest=float(s[i]),smallest=float(s[i+n-1]),product=right is not None)
    return left,correction,meta


def _source(where,key,values):
    path=where/(key+".npy")
    with path.open("xb")as f:
        np.save(f,values,allow_pickle=False)
    return dict(file=path.name,sha256=hashfile(path))


def prepare(project,settings,output,*,parent="base",max_elements=1<<25):
    """Write a self-contained switch plan and a simultaneous recipe in a new directory.

    settings accepts gates, an ordered list of names, a two-endpoint ramp of
    *additive* offsets, and bands, a list of {target,rank,gain} settings.
    Optional right names an existing A factor and target then names B.
    The memory bound applies before matrices are decoded. A large dense SVD
    still needs several times its input size as workspace.
    """
    if isinstance(settings,(str,Path)):settings=load(settings)
    keys(settings,[],["gates","ramp","bands","limits"])
    as_int(max_elements,"maximum matrix size",1)
    gates=settings.get("gates",[])
    bands=settings.get("bands",[])
    require(type(gates)is list and type(bands)is list and 0<len(gates)+len(bands)<=4096,
            "Provide one or more named gates or matrix bands")
    groups=[]
    details=[]
    seen=set()
    anchors=set()
    project.verify_base()
    binding=dict(base=project.base_id,parent=parent,weights=project.logical_id(parent))
    dest=Path(output).resolve()
    require(not dest.is_relative_to(project.root)and not dest.is_relative_to(project.model.path),
            "Keep the spectrum plan outside model and history directories")
    def add(target,op,detail):
        require(target not in seen,"Use each destination only once")
        seen.add(target)
        groups.append(dict(name=target,edits=[dict(target=target,**op)]))
        details.append(dict(target=target,**detail))
    if gates:
        ramp=settings.get("ramp")
        require(type(ramp)is list and len(ramp)==2,"Supply first and last additive gate offsets")
        l,r=map(number,ramp)
        require(len(gates)>1 or l==r,"Use equal endpoints for a single gate")
        for k,offset in zip(gates,np.linspace(l,r,len(gates))):
            project.model.slot(name_ok(k))
            require(offset!=0 and math.isfinite(offset),"Remove zero or invalid offsets from the requested ramp")
            add(k,dict(op="add",value=float(offset),broadcast=True),dict(offset=float(offset)))
    else:
        require("ramp"not in settings,"Ramp has no gates")
    def read(key):
        slot=project.model.slot(name_ok(key))
        require(len(slot.shape)==2 and math.prod(slot.shape)<=max_elements,"Matrix outside the requested SVD budget")
        return project.read(key,parent)
    with publish_dir(dest) as root:
        for index,row in enumerate(bands):
            keys(row,["target","rank","gain"],["right","start","tie_tolerance"])
            key=name_ok(row["target"])
            right=None
            if "right"in row:
                name=name_ok(row["right"])
                anchors.add(name)
                right=read(name)
            left,correction,meta=band(read(key),row["rank"],row["gain"],right=right,
                    start=row.get("start",0),tie_tolerance=row.get("tie_tolerance",1.e-6))
            if right is not None:meta["right"]=name
            add(key,dict(op="low_rank",B=_source(root,f"U-{index}",left),
                        A=_source(root,f"R-{index}",correction)),meta)
        require(seen.isdisjoint(anchors),"A right factor also appears as a destination")
        plan=dict(groups=groups,limits=settings.get("limits",{}),binding=binding)
        recipe=dict(label="singular bands and gates",
                    edits=[g["edits"][0]for g in groups],limits=plan["limits"],binding=binding)
        from .edits import edits_by_tensor
        edits_by_tensor(recipe)
        project.verify_base()
        report=dict(type="workshop.spectrum.v1",binding=binding,choices=details)
        for filename,record in [("groups",plan),("recipe",recipe),("diagnostics",report)]:
            json_new(root/(filename+".json"),record)
    return report


def stage(project,settings,*,parent="base",validate=None,**options):
    """Create one reversible candidate. All intermediate arrays may be discarded afterward."""
    with tempfile.TemporaryDirectory(prefix="workshop-spectrum-")as temp:
        root=Path(temp)/"plan"
        report=prepare(project,settings,root,parent=parent,**options)
        revision=project.stage(root/"recipe.json",parent=parent,validate=validate)
        return dict(report,revision=revision)
