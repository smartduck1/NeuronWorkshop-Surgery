"""Test donor connections against fresh paired responses and shuffled controls.

Use propose() to produce editable campaign groups. The number of channels,
names, storage orientation and activation functions come from the caller.
Pairing is a proposal mechanism. Validation and final evaluation must run
through the actual model before a task improvement can be claimed.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np

from .common import as_int,digest,keys,load,name_ok,number,require,sha
from .edits import Inputs
from .formats import open_model
from .transplant import Pair,_matrix,_prepare_map


def _normalize(x):
    scale=np.max(np.abs(x),axis=0)
    a=np.divide(x,scale,out=np.zeros_like(x),where=scale>0)
    active=np.ptp(a,axis=0)>np.finfo(float).eps*max(32,len(a))
    a-=a.mean(axis=0)
    length=np.linalg.norm(a,axis=0)
    return np.divide(a,length,out=np.zeros_like(a),where=active&(length>0))


def _split(left,right):
    def hashed(x):
        return {row.tobytes()for row in np.where(x==0,0,x)}
    require(left.shape[1]==right.shape[1] and not hashed(left).intersection(hashed(right)),
            "Keep calibration and check samples disjoint and aligned in width")


def validate_matches(host,donor,fit_host,fit_donor,check_host,check_donor,*,
         sources=None,targets=None,count=1,minimum=.65,margin=.02,permutations=127,
         alpha=.05,seed=72147,max_pairs=4_000_000):
    """Choose on fit rows only. Score fixed pairs on separate matched rows.

    Shuffled draws permute entire donor rows. Each null observation is the
    maximum correlation over all proposed pairs at this site. This is an
    exchangeability check. Use independent examples, never adjacent frames
    from the same clip or alternate repetitions of the same inputs.
    """
    reps=as_int(permutations,"permutations",19,65535)
    require(0<number(alpha)<=1 and alpha>=1/(reps+1),"Use more permutations for that alpha")
    seed=as_int(seed,"permutation seed",0)
    a,b,c,d=map(_matrix,(fit_host,fit_donor,check_host,check_donor))
    require(len(a)==len(b)and len(c)==len(d) and min(len(a),len(c))>=4,"Use two sets of paired rows")
    _split(a,c)
    _split(b,d)
    # Evaluation rows must represent separate examples. Reject obvious repeated pairs.
    require(len(np.unique(np.column_stack([c,d]),axis=0))==len(c),"Repeated check pair")
    candidate=host.suggest(donor,a,b,sources=sources,targets=targets,count=count,
                           min_similarity=minimum,min_margin=margin,max_pairs=max_pairs)
    if not candidate:return []
    x=_normalize(host.hidden(c,[r["target"]for r in candidate]))
    y=_normalize(donor.hidden(d,[r["source"]for r in candidate]))
    require(np.isfinite(x).all()and np.isfinite(y).all(),"Nonfinite held activation")
    real=np.einsum("ij,ij->j",x,y)
    rng=np.random.default_rng(seed)
    null=np.empty(reps)
    for i in range(reps):
        null[i]=np.max(np.einsum("ij,ij->j",x,y[rng.permutation(len(x))]))
    out=[]
    for pair,observed in zip(candidate,real):
        p=(1+np.count_nonzero(null>=observed-1.e-12))/(1+reps)
        out.append(dict(pair,held_similarity=float(np.clip(observed,-1,1)),
                        shuffled_max=float(null.max()),p_max=float(p),
                        passes=bool(observed>0 and observed>=minimum and p<=alpha)))
    return out


def _edits(host,donor,pair,alignment,strength,gain):
    """Store just the selected incoming row, gate, biases and outgoing column."""
    i=pair["target"]
    state=host.graft(donor,[pair["source"]],targets=[i],alignment=alignment,
                     strength=strength,gain=gain)
    edits=[]
    for role,key in host.roles.items():
        v=state[key]
        old=host.weights[role]
        if role in host.flipped:old=old.T
        index=[i]if v.ndim==1 else ([None,i]if (role=="down")!=(role in host.flipped)else [i,None])
        sl=tuple(slice(None)if k is None else k for k in index)
        if np.array_equal(old[sl],v[sl]):continue
        edits.append(dict(op="set",target=key,slice=index,value=v[sl].tolist()))
    return edits


def propose(project,donor,plan,*,parent="base",trusted=False,source_dir=None):
    """Build a small campaign of direct coordinate edits without modifying either model.

    The plan has sites, each containing host, donor, fit_host, fit_donor,
    check_host and check_donor. Optional match settings go under match.
    Supply independent response maps under alignment for different hidden sizes.
    The result contains actual donor-derived weight values. Treat it as model data.
    """
    if isinstance(plan,(str,Path)):
        filename=Path(plan).resolve(strict=True)
        if source_dir is None:source_dir=filename.parent
        plan=load(filename)
    keys(plan,["sites"],["limits","exclude","signals"],label="wiring request")
    sites=plan["sites"]
    require(type(sites)is list and sites,"Provide a site list")
    project.verify_base()
    source=open_model(donor,trusted=trusted)
    snapshot=source.snapshot()
    if "signals"in plan:
        info=plan["signals"]
        keys(info,["host","weights","parent","donor","recordings","different_inputs"])
        require(info["host"]==project.base_id and info["weights"]==project.logical_id(parent)
                and info["parent"]==parent and info["donor"]==digest(snapshot),
                "Wrong host checkpoint or donor for these signals")
    reader=Inputs(Path(source_dir or Path.cwd()),trusted=trusted)
    view=project.overlay(parent)
    groups=[]
    details=[]
    seen=set()
    for idx,site in enumerate(sites):
        captures=["fit_host","fit_donor","check_host","check_donor"]
        keys(site,["host","donor",*captures],
             ["name","match","strength","gain","alignment"],label="paired capture")
        label=name_ok(site.get("name",f"Site {idx+1}"))
        host=Pair(lambda key:project.model.slot(key).decode(view.resolve(key)),site["host"])
        give=Pair(source.read,site["donor"])
        require(seen.isdisjoint(host.roles.values()),"Put shared host weights in a single site")
        seen.update(host.roles.values())
        config=site.get("match",{})
        keys(config,[],["sources","targets","count","minimum","margin","permutations","alpha","seed","max_pairs"])
        rows={k:reader.read(site[k],np.float64) for k in captures}
        matches=validate_matches(host,give,**rows,**config)
        mapping=site.get("alignment")
        if isinstance(mapping,dict):
            mapping={k:v if k=="ridge"else reader.read(v,np.float64)for k,v in mapping.items()}
        alignment=_prepare_map(mapping)
        strength=number(site.get("strength",.1))
        gain=number(site.get("gain",1.))
        require(0<strength<=1 and gain!=0,"Use a positive blend up to 1 and nonzero gain")
        for pair in matches:
            if not pair["passes"]:continue
            ops=_edits(host,give,pair,alignment,strength,gain)
            pair["changes"]=len(ops)
            if not ops:continue
            name=f"{idx+1} {label} {pair['source']} to {pair['target']}"
            groups.append(dict(name=name,edits=ops))
        details.append(dict(name=label,matches=matches,strength=strength,gain=gain,
                    fit_rows=len(rows["fit_host"]),check_rows=len(rows["check_host"]),
                    captures={k:sha(np.ascontiguousarray(x).tobytes())for k,x in rows.items()}))
    reader.verify()
    project.verify_base()
    require(source.snapshot()==snapshot,"Donor changed while selecting connections")
    campaign=dict(groups=groups,limits=plan.get("limits",{"collateral":0,"erased":0}),
                  exclude=plan.get("exclude",[]))
    data=dict(type="workshop.wiring.v1",base=project.base_id,parent=parent,donor=digest(snapshot),
              sites=details,campaign=campaign,has_proposals=bool(groups))
    if "signals"in plan:data["signals"]=plan["signals"]
    return dict(**data,id=digest(data))


def compile_groups(project,proposal,*,selected=None,label="Wired test"):
    """Stage a selected set of groups at the exact parent used to compute them."""
    require(proposal["type"]=="workshop.wiring.v1" and proposal["base"]==project.base_id and
            proposal["id"]==digest({k:v for k,v in proposal.items()if k!="id"}),
            "Wrong model or changed wiring proposal")
    campaign=proposal["campaign"]
    groups=campaign["groups"]
    if selected is None:selected=list(range(len(groups)))
    require(type(selected)is list and selected and
            all(type(i)is int and 0<=i<len(groups)for i in selected) and len(set(selected))==len(selected),
            "Choose distinct passing connection groups")
    edits=[op for i in selected for op in groups[i]["edits"]]
    return project.stage(dict(label=label,edits=edits,limits=campaign["limits"],exclude=campaign.get("exclude",[])),parent=proposal["parent"])
