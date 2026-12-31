"""Screen many sparse changes through a shared sequence of dense operators.

A transient basis spans the *differences in activations over candidates* at
each depth. It is recomputed after every nonlinearity. Edits to tied weights
are applied at every visit. When the candidate activations no longer share a
compact basis, use ordinary matrix products. The error estimate decides which
individual predictions to replay. It is not a formal floating-point proof.
A proposed revision is separately checked on the uncompressed classifier.
"""
from __future__ import annotations

from collections import defaultdict
import math
import numpy as np

from . import partition
from .common import as_int,keys,number,require
from .evaluation import panel_spec
from . import projection
from .runners import Sequential


def _numbers(x,ndim):
    a=np.asarray(x)
    require(a.dtype.kind in "fiu"and a.ndim==ndim and a.size and np.isfinite(a).all(),
            "Supply nonempty, finite real arrays of the declared shape")
    return a.astype(np.float64,copy=False)


def _activate(a,kind):
    if kind=="linear":return a
    if kind=="relu":return np.maximum(a,0.)
    if kind=="silu":return a/(1+np.exp(np.clip(-a,-700,700)))
    if kind=="tanh":return np.tanh(a)
    if kind=="gelu":return .5*a*(1.+np.vectorize(math.erf,otypes=[float])(a/np.sqrt(2.)))
    raise ValueError("Unknown activation")


def _orientation(weights,layer,columns):
    tag=layer["weight"]
    require(tag in weights,"Missing weight "+tag)
    w=weights[tag]
    require(w.ndim==2,'Expected a 2-D weight')
    if not layer.get("transpose"):w=w.T
    b=None
    if "bias" in layer:
        name=layer["bias"]
        require(name in weights,"Missing bias "+name)
        b=weights[name]
        require(b.ndim==1,"Expected a 1-D bias")
    require(w.shape[0]==columns and (b is None or len(b)==w.shape[1]),"Incompatible layer geometry")
    return w,b


def _change_table(weights,names,change):
    """Values are the absolute stored coordinates for each candidate. Row zero is the parent."""
    require(type(change)is list and change,"List one or more changing coordinates")
    groups=defaultdict(list)
    count=None
    used=set()
    for row in change:
        keys(row,["target","index","values"])
        name=row["target"]
        require(name in names,"The chosen coordinate is not used by this path")
        w=np.asarray(weights[name])
        index=row["index"]
        require(type(index)in (list,tuple) and len(index)==w.ndim,"Wrong coordinate rank")
        point=tuple(as_int(i,"index",0,n-1)for i,n in zip(index,w.shape))
        require((name,point) not in used,"Repeated coordinate")
        used.add((name,point))
        values=_numbers(row["values"],1)
        if count is None:count=len(values)
        require(len(values)==count,"Candidate counts do not match")
        baseline=float(w[point])
        amounts=np.concatenate([[baseline],values])
        groups[name].append((point,amounts,amounts-baseline))
    return count+1,groups


def _length(x):
    return np.sqrt(np.einsum("...i,...i->...",x,x))


def _norms(w,visits,rows,limit):
    """Upper estimates for the operator and Frobenius norms, including tied transposes.

    A row-sum bound on the smaller Gram matrix is worth computing for wide
    searches over many examples. Otherwise bound via absolute row and column
    sums. Work in chunks when a copy of the full absolute matrix would be big.
    """
    fro=float(np.sqrt(np.einsum("ij,ij->",w,w)))
    depth=min(w.shape)
    if depth<=min(2048,max(64,rows*visits)) and depth*depth*8*3<=limit:
        small=w if w.shape[0]==depth else w.T
        gram=small@small.T
        np.abs(gram,out=gram)
        gain=math.sqrt(float(gram.sum(1).max()))
    else:
        if w.shape[1]>w.shape[0]:w=w.T
        cols=np.zeros(w.shape[1])
        peak=0.
        step=max(1,limit//(w.shape[1]*8*4))
        for i in range(0,len(w),step):
            part=np.abs(w[i:i+step])
            peak=max(peak,float(part.sum(1).max()))
            cols+=part.sum(0)
        gain=math.sqrt(peak)*math.sqrt(float(cols.max()))
    return min(gain,fro),fro


def _basis(x,rank,tol):
    """Deterministic complete-pivot elimination over the candidate axis."""
    n,b,d=x.shape
    if n<=1 or rank<0:return None
    if x.strides[0]==0:return np.ones((n,1)),x[:1],np.zeros((n,b))
    values=x.reshape(n,-1)
    residual=values-values[0]
    threshold=tol*max(1.,float(np.max(np.abs(values))))
    maps=[np.ones(n)]
    states=[values[0]]
    for _ in range(min(rank,n-1)):
        loc=int(np.abs(residual).argmax())
        i,k=divmod(loc,b*d)
        pivot=residual[i,k]
        if abs(pivot)<=threshold:break
        if len(maps)+1>=n:return None
        row=residual[i].copy()
        col=residual[:,k]/pivot
        residual-=col[:,None]*row
        states.append(row)
        maps.append(col)
    if np.max(np.abs(residual))>threshold:return None
    table=np.stack(maps,axis=1)
    stack=np.stack(states)
    residual=_length((values-table@stack).reshape(n,b,d))
    return table,stack.reshape(-1,b,d),residual


def _take(actual,groups,candidate):
    """Set physical coordinates before an independent ordinary forward pass."""
    state=dict(actual)
    for name,settings in groups.items():
        data=actual[name].copy()
        for index,stored,_ in settings:data[index]=stored[candidate]
        state[name]=data
    return state


def _full(weights,layers,x):
    for layer in layers:
        w,b=_orientation(weights,layer,x.shape[1])
        x=x@w
        if b is not None:x=x+b
        x=_activate(x,layer.get("activation","linear"))
        require(np.isfinite(x).all(),"Nonfinite dense replay")
    return x


def _checker(a):
    require(np.isfinite(a).all(),"Nonfinite prediction. Reduce the proposed edits or use direct evaluation.")
    return a


def _grow(q,update,cap,tol):
    """Extend the candidate basis only along directions created by the edited columns."""
    residual=update-q@(q.T@update)
    threshold=tol*max(1.,float(np.max(np.abs(update))))
    while True:
        loc=int(np.abs(residual).argmax())
        i,k=divmod(loc,residual.shape[1])
        if abs(residual[i,k])<=threshold:return q
        if q.shape[1]>=cap:return None
        col=residual[:,k].copy()
        for _ in range(2):col-=q@(q.T@col)
        size=np.linalg.norm(col)
        if not np.isfinite(size) or size<np.finfo(float).tiny:return None
        col/=size
        residual-=col[:,None]*(col@residual)
        q=np.column_stack([q,col])


def _advance(layer,pair,w,b,changes,error,rank,tol,norms,carry):
    """Keep a linear run factored. Only edited input and output coordinates become dense.

    The first column of Q is always the normalized constant. Biases thus
    enter one row of the projected state. A failed expansion materializes
    all candidates before applying the next layer.
    """
    q,state=pair
    n,r=q.shape
    _,batch,width=state.shape
    out=w.shape[1]
    activation=layer.get("activation","linear")
    carry=carry and activation=="linear"
    y=(state.reshape(-1,width)@w).reshape(r,batch,out)
    if b is not None:y[0]+=b*math.sqrt(n)
    # All terms for a destination are accumulated before extending Q.
    params=changes.get(layer["weight"],())
    biases=changes.get(layer.get("bias"),())
    orient=bool(layer.get("transpose"))
    targets=sorted({ij[int(orient)] for ij,_,_ in params}|{j for (j,),_,_ in biases})
    updates=np.zeros((n,batch,len(targets)))
    columns={k:j for j,k in enumerate(targets)}
    extra=np.zeros(n)
    dc=np.zeros(n)
    for (i,j),_,d in params:
        src,dst=(i,j) if orient else (j,i)
        updates[:,:,columns[dst]]+=d[:,None]*(q@state[:,:,src])
        extra+=np.abs(d)
    for (j,),_,d in biases:
        updates[:,:,columns[j]]+=d[:,None]
        dc+=np.abs(d)
    residue=np.zeros_like(error)
    if targets and carry:
        flat=updates.reshape(n,-1)
        # Avoid a large Q even when a caller requests an unusually high rank.
        cap=min(rank+1,n-1,max(r,batch*max(width,out)))
        expanded=_grow(q,flat,cap,tol)
        if expanded is None:
            carry=False
        else:
            h=expanded.T@flat
            residue=_length((flat-expanded@h).reshape(updates.shape))
            if len(h)>r:
                block=np.zeros((len(h),batch,out))
                block[:r]=y
                y=block
            y[:,:,targets]+=h.reshape(-1,batch,len(targets))
    else:
        expanded=q
    if carry:
        result=(expanded,_checker(y))
    else:
        y=(q@y.reshape(r,-1)).reshape(n,batch,out)
        if targets:y[:,:,targets]+=updates
        result=_checker(_activate(_checker(y),activation))
    gain,fro=norms
    bound=error*(gain+extra[:,None])+residue
    magnitude=(np.abs(q)@_length(state))*(fro+extra[:,None])+dc[:,None]
    if b is not None:magnitude+=_length(b)
    bound+=np.finfo(float).eps*16*(n+r+width+len(params)+len(biases)+4)*(1.+magnitude)
    if activation in ("silu","gelu"):bound*=1.2
    return result,_checker(bound),dict(weight=layer["weight"],maps=r,candidates=n,full=False,
        carried_maps=int(len(y)) if carry else 0,basis_residual=float(residue.max()),
        max_error_estimate=float(bound.max()),dense_products=int(r*batch*width*out),
        independent_products=int(n*batch*width*out))


def _layer(layer,x,w,b,changes,error,rank,tol,norms,carry=False):
    if isinstance(x,tuple):
        return _advance(layer,x,w,b,changes,error,rank,tol,norms,carry)
    n,batch,width=x.shape
    projected=_basis(x,rank,tol)
    if projected is None:
        rank_used=n
        y=(x.reshape(-1,width)@w).reshape(n,batch,-1)
        residue=np.zeros_like(error)
        amplify=_length(x)
    else:
        coeff,state,residue=projected
        rank_used=len(state)
        core=state.reshape(-1,width)@w
        y=(coeff@core.reshape(rank_used,-1)).reshape(n,batch,-1)
        amplify=np.abs(coeff)@_length(state)
    if b is not None:y+=b
    w_gain,fro=norms
    extra=np.zeros(n)
    dc=np.zeros(n)
    for (i,j),_,d in changes.get(layer["weight"],()):
        src,dst=(i,j)if layer.get("transpose")else(j,i)
        y[:,:,dst]+=d[:,None]*x[:,:,src]
        extra+=np.abs(d)
    if "bias"in layer:
        for (j,),_,d in changes.get(layer["bias"],()):
            y[:,:,j]+=d[:,None]
            dc+=np.abs(d)
    # The discarded basis residual is multiplied by the original weight only.
    # Sparse coordinate changes use the unreconstructed per-candidate input.
    bound=error*(w_gain+extra[:,None])+residue*w_gain
    magnitude=amplify*fro+(_length(x) if projected is not None else amplify)*extra[:,None]+dc[:,None]
    if b is not None:magnitude+=_length(b)
    eps=np.finfo(np.float64).eps
    bound+=eps*16*(width+rank_used+len(changes.get(layer["weight"],()))+4)*(1+magnitude)
    activation=layer.get("activation","linear")
    _checker(y)
    if activation in ("silu","gelu"):bound*=1.2
    return _checker(_activate(y,activation)),_checker(bound),dict(
        weight=layer["weight"],maps=rank_used,candidates=n,full=projected is None,
        basis_residual=float(residue.max()),max_error_estimate=float(bound.max()),
        dense_products=int(rank_used*batch*width*w.shape[1]),
        independent_products=int(n*batch*width*w.shape[1]))


def predict(weights,layers,inputs,changes,*,max_rank=12,tolerance=1.e-10,memory_mib=256,
            check_all=False):
    """Screen a table of absolute coordinate values. Result row 0 is the untouched network.

    Returns NumPy predictions and diagnostics. The diagnostic error estimate
    assumes the listed dense path and ordinary finite float64 arithmetic. It
    cannot cover a device's separate, lower-precision inference graph.
    """
    rank=as_int(max_rank,"basis limit",0,2048)
    tol=number(tolerance,"basis tolerance")
    require(0<=tol<=1 and type(check_all)is bool,"Use a tolerance in [0,1] and a boolean check_all")
    limit=as_int(memory_mib,"working budget",1,1<<20)*(1<<20)
    xx=_numbers(inputs,2)
    layers=Sequential(layers).layers
    names={l[k]for l in layers for k in ("weight","bias") if k in l}
    require(names<=weights.keys(),"Missing weight or bias in the parameter table")
    arrays={key:_numbers(weights[key],np.ndim(weights[key]))for key in names}
    n,edits=_change_table(arrays,names,changes)
    width=peak=xx.shape[1]
    prepared=[]
    for layer in layers:
        w,b=_orientation(arrays,layer,width)
        width=w.shape[1]
        peak=max(peak,width)
        prepared.append((layer,w,b))
    require(width>=2,"A classification head needs at least two outputs")
    # Allow for input, residual, pivot, projection, basis, output and masks.
    # This cap covers the activation scratch, not caller-owned weights or output.
    block=min(len(xx),limit//(n*peak*8*12))
    require(block>0 and n*len(xx)*width*8<=limit,
            "Reduce the candidate count or increase memory_mib for activation and score tables")
    scores=np.empty((n,len(xx),width),np.float64)
    errors=np.empty((n,len(xx)),np.float64)
    logs=[]
    norms={}
    visits=defaultdict(int)
    for layer,w,_ in prepared:visits[layer['weight']]+=1
    for layer,w,_ in prepared:
        name=layer['weight']
        if name not in norms:norms[name]=_norms(w,visits[name],n*len(xx),limit)
    for start in range(0,len(xx),block):
        sample=xx[start:start+block]
        x=np.broadcast_to(sample[None],(n,*sample.shape))
        error=np.zeros((n,len(sample)))
        if rank and n>2 and len(prepared)>2 and prepared[0][0].get("activation","linear")=="linear":
            x=(np.full((n,1),1./math.sqrt(n)),sample[None]*math.sqrt(n))
        budget=rank
        for index,(layer,w,b)in enumerate(prepared):
            x,error,profile=_layer(layer,x,w,b,edits,error,budget,tol,norms[layer['weight']],index+1<len(prepared))
            if profile['full']:budget=-1
            logs.append(dict(depth=index,start=start,**profile))
        scores[:,start:start+len(sample)]=x
        errors[:,start:start+len(sample)]=error
    ordered=np.partition(scores,-2,axis=-1)
    gaps=ordered[:,:,-1]-ordered[:,:,-2]
    unsafe=gaps<=2*errors
    del ordered
    mask=np.ones_like(unsafe)if check_all else unsafe.copy()
    mask[0]=True
    initial=scores.argmax(2)
    drift=0.
    violations=0
    checked_products=0
    cost=sum(w.size for _,w,_ in prepared)
    for i in range(n):
        rows=mask[i]
        if not rows.any():continue
        actual=_full(_take(arrays,edits,i),layers,xx[rows])
        diffs=np.max(np.abs(actual-scores[i,rows]),axis=1)
        violations+=int(np.count_nonzero(diffs>errors[i,rows]))
        drift=max(drift,float(diffs.max()))
        scores[i,rows]=actual
        checked_products+=cost*int(rows.sum())
    # Any observed violation invalidates our skipped checks. Recompute every remaining case.
    fallback=bool(violations)
    if fallback:
        for i in range(n):
            rows=~mask[i]
            if rows.any():
                scores[i,rows]=_full(_take(arrays,edits,i),layers,xx[rows])
                checked_products+=cost*int(rows.sum())
        mask[:]=True
    labels=scores.argmax(2)
    profile=dict(candidates=n-1,cases=len(xx),ambiguous=int(unsafe[1:].sum()),
                 repeated_in_full=int(mask[1:].sum()),recovered_decisions=int((initial!=labels).sum()),
                 checked_max_drift=drift,estimate_violations=violations,all_replayed=bool(mask.all()),
                 dense_products=sum(x["dense_products"]for x in logs),
                 independent_products=sum(x["independent_products"]for x in logs),
                 replay_products=checked_products,
                 note="Dense multiply counts exclude basis work, memory traffic, sparse updates and final validation.")
    return dict(scores=scores,labels=labels,estimates=errors,checked=mask,profile=profile,layers=logs)

def _replay(weights,program,x,panel):
    """Check every requested width and order with the ordinary dense implementation."""
    class Reader:
        def read(self,name):return weights[name]
    network=program._weights(Reader())
    predictions=None
    for width in panel["batches"]:
        for repeat in range(panel["repeats"]):
            idx=np.roll(np.arange(len(x)),-((repeat//2)%len(x)))
            if repeat%2:idx=idx[::-1]
            labels=np.empty(len(x),dtype=np.int64)
            for start in range(0,len(idx),width):
                part=idx[start:start+width]
                logits,_=program._steps(network,x[part],trace=False)
                labels[part]=logits.argmax(axis=1)
            if predictions is None:predictions=labels
            require(np.array_equal(predictions,labels),
                    "Class changed with order or batch width. Use full repeated evaluation.")
    return predictions


def screen(project,plan,panel,*,parent="base",stage=False,check_all=False):
    """Find a promising sparse direction on validation cases. Optionally store one verified revision.

    The protected set includes answers solved by any ancestor on this panel.
    The output recipe is tied to these exact weights. Final approval requires
    a different panel in the real target runtime.
    """
    keys(plan,["layers","scales"],["direction","toward","max_rank","tolerance","memory_mib","limits","label"])
    require(("direction" in plan)^("toward" in plan),
            "Choose either a direction or a reference checkpoint")
    plan=dict(plan)
    panel=panel_spec(panel)
    require(panel.get("split")=="validation","Use a validation panel for screening. Keep final cases separate.")
    require(type(stage)is bool and type(check_all)is bool,"Use boolean controls")
    project.verify_base()
    partition.guard(project.ledger,parent,panel)
    program=Sequential(plan["layers"])
    names={s[k] for s in program.layers for k in ("weight","bias")if k in s}
    values={name:project.read(name,parent).astype("f8") for name in names}
    borrowed={"exclude":[],"validation":[]}
    if "toward" in plan:
        ref=plan["toward"]
        require(type(ref)is str and ref!=parent,"Select a different checkpoint for the direction")
        partition.guard(project.ledger,ref,panel)
        borrowed=partition.reserved(project.ledger,ref)
        # Training takes precedence if a known example had both roles on the other lineage.
        borrowed["validation"]=sorted(set(borrowed["validation"])-set(borrowed["exclude"]))
        moves=[]
        for name in sorted(names):
            before=values[name]
            after=project.read(name,ref).astype("f8")
            require(before.shape==after.shape and before.ndim in (1,2),"Use vectors and matrices in a dense path")
            changed=before!=after
            require(len(moves)+int(np.count_nonzero(changed))<=8192,
                    "This path differs at more than 8,192 positions. Select a smaller path or enter specific coordinates.")
            for index in zip(*np.nonzero(changed)):
                moves.append(dict(target=name,index=[int(i) for i in index],delta=float(after[index]-before[index])))
        require(moves,"The reference has the same values on this path")
        plan["direction"]=moves
    cases=panel["cases"]
    x=_numbers([r["input"]for r in cases],2)
    final=program.layers[-1]
    require(values[final["weight"]].ndim==2,"Choose a matrix as the classification head")
    outputs=values[final["weight"]].shape[int(final.get("transpose",False))]
    for r in cases:
        require(r.get("grade","exact")=="exact"and all(type(v)is int and 0<=v<outputs for v in r["accept"]),
                "Use exact accepted class numbers. Other grading needs a full evaluation.")
    preview=projection.calculate(project,plan["direction"],plan["scales"],revision=parent,cache=values)
    scales=preview.scales
    groups=preview.groups()
    chosen=[i for i,g in enumerate(groups) if i==g]
    position={k:i for i,k in enumerate(chosen,1)}
    # A single no-op sentinel lets an entirely unchanged scan still verify its baseline.
    subset=preview.stored[chosen] if chosen else preview.before[None,:]
    changes=[dict(target=name,index=list(preview.indices[j]),values=subset[:,j])
             for j,name in enumerate(preview.names)]
    opts={k:plan[k]for k in ("max_rank","tolerance","memory_mib")if k in plan}
    fast=predict(values,program.layers,x,changes,check_all=check_all,**opts)
    ids=[r["id"]for r in cases]
    clusters=partition.clusters(panel)
    def ok(labels):return {r["id"]for r,v in zip(cases,labels)if int(v) in r["accept"]}
    protected={r["id"]for r in cases if r.get("protect")}
    root=None
    for ref in ["base"]+[i for i,_ in project.ledger.path(parent)]:
        params=values if ref==parent else {name:project.read(name,ref) for name in names}
        labels=_replay(params,program,x,panel)
        correct=ok(labels)
        if ref=="base":root=correct
        protected.update(correct)
    prior=labels
    prior_ok=ok(prior)
    condition=panel["min_gains"]
    def measure(labels):
        good=ok(labels)
        gains=good-prior_ok
        losses=protected-good
        rewrites=[k for k,old,v in zip(ids,prior,labels)if k in good and k in prior_ok and old!=v]
        source_gains=sum(bool(gains.intersection(c)) and not losses.intersection(c) for c in clusters)
        return dict(correct=len(good),gains=sorted(gains),losses=sorted(losses),rewrites=rewrites,
                    sources=source_gains,passes=not losses and len(gains)>=max(1,condition) and
                    source_gains>=panel.get("min_sources",0))
    _,table=_change_table(values,names,changes)
    rows=[]
    for i,k in enumerate(scales):
        representative=groups[i]
        outcome=measure(fast["labels"][position.get(representative,0)])
        count=int(np.count_nonzero(preview.stored[i]!=preview.before))
        rejection=preview.errors.get(i)
        if rejection is not None:
            outcome.update(correct=None,gains=[],losses=[],passes=False,rewrites=[],sources=0)
        rows.append(dict(index=i,strength=float(k),changed=count,representative=representative,
                         rejection=rejection,full_schedule=False,**outcome))
    # Validate every shortlisted leader using the physical values, not a predicted grade.
    # If a proposed winner fails, move to the next in rank order. A missed candidate can
    # only cost a search opportunity. It cannot authorize a revision.
    selected=recipe=revision=None
    for item in sorted(rows,key=lambda r:(not r["passes"],-len(r["gains"]),-r["sources"],
                                         abs(r["strength"]),r["index"])):
        if not item["passes"] or not item["changed"]:continue
        ix=position[groups[item["index"]]]
        full=_replay(_take(values,table,ix),program,x,panel)
        item.update(measure(full),full_schedule=True)
        if not item["passes"]:continue
        selected=item["index"]
        recipe=dict(label=plan.get("label","Dense direction screen"),edits=preview.edits(selected),
                    exclude=borrowed["exclude"],
                    validation=sorted(set(borrowed["validation"]).union(partition.panel_keys(panel))),
                    limits=projection.protected(plan.get("limits")),
                    binding=dict(base=project.base_id,parent=parent,weights=project.logical_id(parent)))
        if stage:
            def test_stored(pending):
                actual={k:pending.read(k)for k in names}
                expected=_take(values,table,ix)
                require(all(np.array_equal(actual[k],expected[k]) for k in names),
                        "Stored values differ from forecast. No revision was committed.")
                reread=_replay(actual,program,x,panel)
                return bool(np.array_equal(reread,full) and measure(reread)["passes"])
            revision=project.stage(recipe,parent=parent,validate=test_stored)
        break
    project.verify_base()
    return dict(type="workshop.direction-screen.v1",base=project.base_id,parent=parent,
                toward=plan.get("toward"),coordinates=len(changes),
                storage=dict(distinct=len(chosen),unchanged=groups.count(-1),rejected=len(preview.errors),
                             shared_blocks=preview.shared),
                revision=revision,recipe=recipe,selected=selected,rows=rows,
                base_correct=len(root),parent_correct=len(prior_ok),protected=len(protected),
                panel_size=len(ids),repeats=panel["repeats"],batches=panel["batches"],
                profile=fast["profile"],layers=fast["layers"],
                note="Validation only. Rows without a full schedule are screening estimates. Use independent test cases for promotion.")
