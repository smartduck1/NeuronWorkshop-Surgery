"""Learn only cross-stream cells in a woven model using separate training and validation data.

Inputs are batches keyed by stream name. Labels map a subset of output
streams to integer class arrays. Original diagonal weights and biases are
constant. Candidate choice uses validation only. Always test the exported
weights through their normal runtime and an independent panel.
"""
from __future__ import annotations
import math
import numpy as np

from .common import as_int,digest,keys,number,optional,require
from .edits import numeric
from .partition import training_keys,reserved
from .weave import _layout


def _batch(spec,payload):
    names=spec["streams"]
    stages=spec["stages"]
    keys(payload,["inputs","labels"],["sources"])
    data=payload["inputs"]
    labels=payload["labels"]
    require(type(data)is dict and set(data)==set(names),"Provide all input streams")
    require(type(labels)is dict and labels and set(labels)<=set(names),"Choose labeled output streams")
    dtype=np.float32 if spec["precision"]=="F32"else np.float64
    xs=[numeric(data[k],dtype)for k in names]
    for k,t in zip(names,xs):
        a,b=stages[0]["inputs"][k]
        require(t.ndim==len(stages[0]["shape"])and t.shape[1]==b-a and len(t)==len(xs[0])and
                t.shape[2:]==xs[0].shape[2:],"Feature shapes disagree")
    x=np.concatenate(xs,axis=1)
    y={}
    for k,v in labels.items():
        a,b=stages[-1]["outputs"][k]
        z=np.asarray(v)
        require(z.dtype.kind in "iu"and z.shape==(len(x),)and b-a>=2 and
                z.min()>=0 and z.max()<b-a,"Expected one valid class index per example")
        y[k]=z.astype(np.int64)
    if spec["format"]=="onnx":
        examples=({f"input.{k}":t[i].tolist()for k,t in zip(names,xs)} for i in range(len(x)))
    else:examples=x.tolist()
    ids=training_keys(examples)
    require(len(ids)==len(x),"Repeated fitting example")
    # Bind original representations as well as dtype-rounded features.
    if spec["format"]=="onnx":
        raw=[np.asarray(data[k]) for k in names]
        exact=training_keys({f"input.{k}":t[i].tolist()for k,t in zip(names,raw)} for i in range(len(x)))
    else:exact=training_keys(np.concatenate([np.asarray(data[k])for k in names],axis=1).tolist())
    sources=[]
    if "sources"in payload:
        tags=payload["sources"]
        require(len(tags)==len(x),"Supply one source group per example")
        sources=training_keys([v.item()if isinstance(v,np.generic)else v for v in tags])
    return x,y,set(ids)|set(exact)|set(sources)


def available(layout):
    """List each eligible directed connection and its stored output-by-input shape."""
    result=[]
    for i,s in enumerate(layout["stages"]):
        for a in layout["streams"]:
            for b in layout["streams"]:
                if a==b:continue
                u,v=s["inputs"][a]
                r,t=s["outputs"][b]
                result.append(dict(name=f"{i}.{a}.to.{b}",stage=i,source=a,target=b,
                                   shape=[t-r,v-u,*s["shape"][2:]]))
    return result


def _stats(outputs,y,original):
    result={}
    for tag,target in y.items():
        before=original[tag].argmax(1)==target
        now=outputs[tag].argmax(1)==target
        result[tag]=dict(total=len(now),baseline=int(before.sum()),correct=int(now.sum()),
                         gained=int((now&~before).sum()),lost=int((before&~now).sum()))
    return result


def _criterion(scores,loss_cost):
    net=[(s["gained"]-loss_cost*s["lost"])/s["total"]for s in scores.values()]
    return min(net),sum(net)/len(net),-sum(s["lost"]for s in scores.values())


def fit(project,layout,training,validation,*,parent="base",enabled=None,epochs=30,step=.003,
        batch=128,penalty=.01,retain=1.,margin=.25,limit=.75,loss_cost=1.5,seed=742,device="cpu"):
    """Return a candidate plan plus validation measurements at every epoch.

    loss_cost weights prior-correct losses when ranking checkpoints by
    their worst output stream. retain is the coefficient on a hinge penalty
    on previously correct training decisions. Each connection has a Frobenius
    norm cap relative to the original incoming weights of the receiving block.
    Zero-initialized increments mean absent edges. Donor neurons remain intact.
    """
    torch=optional("torch","torch")
    f=torch.nn.functional
    spec=_layout(project,layout)
    project.verify_base()
    as_int(epochs,"epochs",1,10000)
    as_int(batch,"batch size",1)
    as_int(seed,"seed",0,2**53-1)
    require(number(step)>0 and number(penalty)>=0 and number(retain)>=0 and number(margin)>=0
            and number(limit)>0 and number(loss_cost)>=1,"Invalid optimization settings")
    options=available(spec)
    if enabled is not None:
        require(type(enabled)in (list,tuple)and len(enabled)==len(set(enabled))and
                set(enabled)<={x["name"] for x in options},"Unknown or repeated connections")
        options=[x for x in options if x["name"]in enabled]
    require(options,"No selected links")
    train,labels,train_ids=_batch(spec,training)
    validate,targets,val_ids=_batch(spec,validation)
    used=reserved(project.ledger,parent)
    require(set(labels)==set(targets)and not val_ids.intersection(train_ids|set(used["exclude"])),
            "Training and validation labels differ or inputs overlap")
    steps=spec["stages"]
    dtype=torch.float32 if spec["precision"]=="F32"else torch.float64
    def tensor(x,dt=dtype):
        return torch.as_tensor(x,dtype=dt,device=device)
    def batch_data(x,y):
        return tensor(x),{n:tensor(t,torch.long)for n,t in y.items()}
    x,y=batch_data(train,labels)
    v,z=batch_data(validate,targets)
    base=[(tensor(project.read(s["weight"],parent)),tensor(project.read(s["bias"],parent)))for s in steps]
    products=[]
    params={}
    for item in options:
        i=item["stage"]
        info=steps[i]
        key=item["name"]
        rows=slice(*info["outputs"][item["target"]])
        cols=slice(*info["inputs"][item["source"]])
        own=slice(*info["inputs"][item["target"]])
        cap=limit*float(torch.linalg.vector_norm(base[i][0][rows,own]))
        require(0<cap<math.inf,"A receiving block has no usable input energy")
        params[key]=torch.nn.Parameter(torch.zeros(item["shape"],dtype=dtype,device=device))
        products.append((i,rows,cols,key,cap))

    def predict(data,links):
        weights=[w for w,_ in base]
        if links:
            weights=[w.clone()for w in weights]
            for i,r,c,key,_ in products:
                # Read from the frozen tensor. Entries are pairwise disjoint.
                weights[i][r,c]=base[i][0][r,c]+params[key]
        for w,(_,bias),s in zip(weights,base,steps):
            nd=w.ndim-2
            if nd:
                geom=s["geometry"]
                if "pads"in geom:
                    pads=geom["pads"]
                    order=[length for i in range(nd-1,-1,-1)for length in (pads[i],pads[i+nd])]
                    data=f.pad(data,order)
                fn=(f.conv1d,f.conv2d,f.conv3d)[nd-1]
                data=fn(data,w,bias,stride=geom.get("strides",1),dilation=geom.get("dilations",1))
            else:data=f.linear(data,w,bias)
            a=s["activation"]
            if a!="linear":data={"tanh":torch.tanh,"relu":f.relu,"silu":f.silu}[a](data)
            if s["reduce"]:data=data.flatten(2).mean(2)
        require(data.ndim==2 and torch.isfinite(data).all().item(),"Expected finite per-class predictions")
        return {k:data[:,slice(*steps[-1]["outputs"][k])] for k in labels}

    with torch.no_grad():
        origin=predict(x,False)
        check=predict(v,False)
    fixed={k:origin[k].argmax(1)==target for k,target in y.items()}
    optimizer=torch.optim.Adam(list(params.values()),lr=step)
    generator=np.random.default_rng(seed)
    history=[]
    best=None
    selected=None
    for epoch in range(epochs):
        order=generator.permutation(len(x))
        for offset in range(0,len(x),batch):
            ix=tensor(order[offset:offset+batch],torch.long)
            optimizer.zero_grad(set_to_none=True)
            candidate=predict(x[ix],True)
            loss=0.
            for k,scores in candidate.items():
                target=y[k][ix]
                loss=loss+f.cross_entropy(scores,target)
                if retain:
                    actual=scores.gather(1,target[:,None])[:,0]
                    other=scores.scatter(1,target[:,None],-torch.inf).amax(1)
                    loss=loss+retain*(torch.relu(margin+other-actual).square()*fixed[k][ix]).mean()
            loss=loss/len(y)
            if penalty:
                loss+=penalty*sum(params[key].square().sum()/(cap*cap)for _,_,_,key,cap in products)
            require(torch.isfinite(loss).item(),"Unstable training objective")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(params.values()),5.,error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                for _,_,_,key,cap in products:
                    norm=torch.linalg.vector_norm(params[key])
                    params[key].mul_(torch.clamp(cap/torch.clamp_min(norm,torch.finfo(dtype).tiny),max=1.))
        with torch.no_grad():
            prediction=predict(v,True)
            status=_stats(prediction,z,check)
            score=_criterion(status,loss_cost)
            history.append(dict(epoch=epoch+1,streams=status,criterion=list(score)))
            if best is None or score>best:
                best=score
                selected=(epoch+1,{k:t.detach().cpu().numpy().copy()for k,t in params.items()})
    chosen,weights=selected
    links=[]
    for item in options:
        q=weights[item["name"]]
        if not np.any(q):continue
        links.append(dict({k:item[k]for k in ("name","stage","source","target")},value=q.tolist()))
    require(links,"No candidate links received gradient")
    project.verify_base()
    parameters=dict(parent=parent,epochs=epochs,step=step,batch=batch,penalty=penalty,retain=retain,margin=margin,
                    limit=limit,loss_cost=loss_cost,seed=seed,device=str(device),layers=options)
    plan=dict(label="Cross-stream fit",links=links,exclude=sorted(train_ids|val_ids))
    return plan,dict(type="workshop.crossfit.v1",base=project.base_id,plan=digest(plan),layout=spec["id"],
                     training=len(x),validation=len(v),parameters=parameters,history=history,selected=chosen,
                     outcome=history[chosen-1],positive_on_every_stream=best[0]>0,
                     retained_all=all(q["lost"]==0 for q in history[chosen-1]["streams"].values()))


def dataset(path,*,inputs_only=False):
    """Read an NPZ with input.NAME, integer target.NAME and optional sources columns."""
    from pathlib import Path
    require(Path(path).suffix.lower()==".npz","Choose an NPZ")
    with np.load(path,allow_pickle=False)as saved:
        require(len(saved.files)==len(set(saved.files))and
                all(k.startswith(("input.","target."))or k=="sources"for k in saved.files),
                "Use distinct input.NAME, target.NAME and optional sources columns")
        inputs={k[6:]:saved[k]for k in saved.files if k.startswith("input.")}
        if inputs_only:return inputs
        y={k[7:]:saved[k]for k in saved.files if k.startswith("target.")}
        return dict(inputs=inputs,labels=y,**({"sources":saved["sources"]}if "sources"in saved.files else {}))
