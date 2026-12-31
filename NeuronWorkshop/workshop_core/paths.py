"""Counterfactual paths through a user's computation graph.

A graph is a feed-forward *execution*, so a recurrent cell may have many sites
sharing the same parameter object. Unroll recurrence explicitly. Nodes accept
either NumPy arrays or torch tensors. Operations must be deterministic, pure
functions of their arguments and registered state. Never reuse a session if
external state, code, a device setting or an undeclared dependency changes.
"""
from __future__ import annotations

from collections import defaultdict
from contextlib import nullcontext
from dataclasses import dataclass
from graphlib import TopologicalSorter,CycleError
import sys
import math
import numpy as np

from .common import require, number, name_ok, as_int, sha, WorkshopError


@dataclass(frozen=True)
class Point:
    """A proposed additive edit at one stored parameter index."""
    site: str
    parameter: str
    index: tuple[int,...]
    delta: float

    def __post_init__(self):
        name_ok(self.site)
        name_ok(self.parameter)
        require(type(self.index)in (tuple,list),"Use an index sequence")
        object.__setattr__(self,"index",tuple(as_int(i,"index") for i in self.index))
        require(number(self.delta)!=0,"Zero step")


@dataclass(frozen=True)
class Link:
    """Inject source @ matrix.T (or a callable result) into the target output.

    A link is a counterfactual activation experiment. Use a physical weight
    patch or a rebuilt graph to persist that operation in a native model.
    """
    source: str
    target: str
    matrix: object=None
    gain: float=1.

    def __post_init__(self):
        name_ok(self.source)
        name_ok(self.target)
        require(number(self.gain)!=0 and self.source!=self.target,"Degenerate link")


@dataclass
class Trial:
    values:dict
    visited:tuple
    reused:tuple
    drift:dict
    verified:bool=False

    def result(self,key):
        return self.values[key]


def _torch(x):
    return "torch" in sys.modules and isinstance(x,sys.modules["torch"].Tensor)


def _copy(x,grad=False):
    if _torch(x):
        return x.clone() if grad else x.detach().clone()
    require(type(x)is np.ndarray,"One tensor or ndarray is required per site")
    return x.copy()


def _array(x):
    if _torch(x):
        value=x.detach().cpu()
        if value.is_floating_point():
            value=value.double()
        return value.numpy()
    return x


def _check(x):
    if _torch(x):
        require(x.numel() and not x.is_complex() and x.device.type!="meta"
                and x.layout==sys.modules["torch"].strided and bool(x.isfinite().all()),
                "Expected a finite, nonempty real tensor")
    else:
        require(type(x)is np.ndarray and x.dtype.kind in "buif" and x.size and np.isfinite(x).all(),
                "Expected a finite real array")
    return x


def _shape(x,ref):
    require(type(x)is type(ref) and x.shape==ref.shape and x.dtype==ref.dtype and
            (not _torch(x) or x.device==ref.device),"An intervention changed a site layout")
    return _check(x)


def _stamp(x,strict):
    if _torch(x):
        track=getattr(x,"is_inference",lambda:False)()
        version=None if track else x._version
        return (id(x),str(x.device),tuple(x.shape),x.dtype,version,
                sha(memoryview(np.ascontiguousarray(_array(x))).cast("B")) if strict or track else None)
    return (id(x),x.shape,x.dtype,sha(memoryview(np.ascontiguousarray(x)).cast("B")))


def _effect(old,new):
    # Compare in the producing runtime. Transfer only the summary to CPU.
    if _torch(old):
        import torch
        a,b=old.detach(),new.detach()
        mask=a!=b
        n=int(mask.sum())
        if n and a.device.type=="mps":
            a,b=a.cpu(),b.cpu()
        d=(a.to(torch.float64)-b.to(torch.float64)).abs() if n else None
        if n:
            i=int(d.flatten().argmax())
            peak=float(d.max())
    else:
        n=int((old!=new).sum())
        if n:
            d=np.abs(old.astype(float)-new.astype(float))
            i=int(d.argmax())
            peak=float(d.max())
    return dict(elements=math.prod(old.shape),changed=n,max_abs=peak if n else 0.,
                peak_index=list(map(int,np.unravel_index(i,tuple(old.shape))))if n else None)


class SignalGraph:
    """Describe a single inference without assuming a family or layer numbering.

    add(name, parents, op) calls op(*parents). With state={"w": array},
    add calls op(state, *parents). For torch modules omit state. Parameters,
    persistent buffers and shared parameter uses are detected automatically.
    Names used as parents but not declared as nodes are external inputs.
    """
    def __init__(self):
        self._nodes={}

    def add(self,name,parents,op,*,state=None):
        name_ok(name)
        require(name not in self._nodes and callable(op),"Repeated site or invalid callable")
        require(isinstance(parents,(list,tuple)),"Specify an ordered list of parent names")
        parents=tuple(name_ok(p) for p in parents)
        module="torch" in sys.modules and isinstance(op,sys.modules["torch"].nn.Module)
        require(state is None or (not module and type(state)is dict and state),
                "Pass state only for a plain function")
        if state is not None:
            for k,x in state.items():
                name_ok(k)
                _check(x)
        self._nodes[name]=(parents,op,state,module)
        return self

    @classmethod
    def sequential(cls,modules,*,input_name="input"):
        """Linear chain. A dict preserves meaningful caller-provided names."""
        out=cls()
        parent=input_name
        for key,op in (modules.items() if hasattr(modules,"items") else enumerate(modules)):
            require(str(key)!=input_name,"Choose a distinct input name")
            out.add(str(key),[parent],op)
            parent=str(key)
        return out

    def capture(self,inputs,*,strict=False):
        """Cache a clean pass. strict hashes torch values in addition to version checks."""
        return Session(self,inputs,strict=strict)


class Session:
    """A frozen set of inputs and computed values. No module parameters are patched in place."""
    def __init__(self,graph,inputs,*,strict=False):
        self._nodes=dict(graph._nodes)
        self._strict=strict
        needed={p for parents,*_ in self._nodes.values() for p in parents}-set(self._nodes)
        require(self._nodes and isinstance(inputs,dict) and set(inputs)==needed,
                f"Provide exactly the external inputs {sorted(needed)}")
        self._inputs={k:_copy(_check(v))for k,v in inputs.items()}
        self._signature,self._params=self._freeze()
        self._torch="torch" in sys.modules and (any(_torch(v) for v in self._inputs.values())
                  or any(module for _,_,_,module in self._nodes.values())
                  or any(_torch(v) for v in self._params.values()))
        self._base=self._run({},(),{},full=True)[0]

    def _freeze(self):
        fingerprint={}
        params={}
        for key,(_,op,state,module)in self._nodes.items():
            if module:
                require(all(not m.training for m in op.modules()),"Set all modules to eval() before capture")
                for k,x in op.named_buffers(remove_duplicate=False):
                    fingerprint[key,"buffer",k]=_stamp(x,self._strict)
                state=dict(op.named_parameters(remove_duplicate=False))
            for k,x in (state or {}).items():
                params[key,k]=x
                fingerprint[key,"parameter",k]=_stamp(x,self._strict)
        return fingerprint,params

    def _guard(self):
        require(self._freeze()[0]==self._signature,"Registered state has changed. Recapture the graph.")

    def baseline(self,key):
        return _copy(self._base[key])

    def _order(self,links):
        deps={key:set(v[0]) for key,v in self._nodes.items()}
        for link in links:
            require(isinstance(link,Link) and link.target in deps and
                    (link.source in deps or link.source in self._inputs),"Invalid graph endpoint")
            deps[link.target].add(link.source)
        try:
            return tuple(TopologicalSorter(deps).static_order())
        except CycleError as exc:
            raise WorkshopError("Feedback needs explicit time steps. Unroll this cycle.")from exc

    def _run(self,replacements,links,inject,*,full,grad=False):
        self._guard()
        signals=defaultdict(list)
        for link in links:
            require(isinstance(link,Link),"Supply Link instances")
            signals[link.target].append(link)
        by_site=defaultdict(dict)
        for (key,param),x in self._params.items():
            if id(x)in replacements:
                by_site[key][param]=replacements[id(x)]
        touched=set(inject)|set(signals)|set(by_site)
        require(set(inject)<=set(self._inputs)|set(self._nodes),"Unknown injection site")
        values={}
        seen=[]
        skip=[]
        if self._torch:
            import torch
            context=torch.enable_grad() if grad else torch.no_grad()
        else:
            context=nullcontext()
        with context:
            for key in self._order(links):
                if key in self._inputs:
                    out=self._inputs[key]
                elif (not full and key not in touched and
                      not touched.intersection(self._nodes[key][0])):
                    skip.append(key)
                    values[key]=self._base[key]
                    continue
                else:
                    parents,op,state,module=self._nodes[key]
                    args=tuple(_copy(values[p],grad)for p in parents)
                    patch=by_site.get(key,{})
                    if module and patch:
                        out=torch.func.functional_call(op,patch,args,tie_weights=False)
                    elif state is not None:
                        out=op({k:_copy(x,grad)for k,x in (state|patch).items()},*args)
                    else:
                        out=op(*args)
                    for link in signals[key]:
                        u=_copy(values[link.source],grad)
                        m=link.matrix
                        if m is not None:
                            if callable(m):
                                u=m(u)
                            else:
                                require(_check(m).ndim==2 and _torch(u)==_torch(m),"Invalid link projection")
                                u=u@m.T
                        out=out+_shape(u,out)*link.gain
                    seen.append(key)
                    touched.add(key)
                if key in inject:
                    change=inject[key]
                    new=change(_copy(out,grad))if callable(change)else change
                    out=_shape(new,out)
                if hasattr(self,"_base"):
                    _shape(out,self._base[key])
                values[key]=_copy(_check(out),grad)
        self._guard()
        return values,tuple(seen),tuple(skip)

    def _position(self,point):
        require(isinstance(point,Point) and (point.site,point.parameter)in self._params,
                "Unknown weight. Supply a Point with an exact site and parameter name.")
        x=self._params[point.site,point.parameter]
        ix=point.index
        require(len(ix)==x.ndim and all(i<n for i,n in zip(ix,x.shape)),"Index outside parameter")
        if _torch(x):
            require(x.is_floating_point(),"Only floating-point probes support Point edits")
            old=float(x[ix].detach())
            new=float(x.new_tensor(old+point.delta))
        else:
            require(x.dtype.kind=="f","Only floating-point probes support Point edits")
            old=float(x[ix])
            new=float(x.dtype.type(old+point.delta))
        require(new!=old and np.isfinite(new),"Change vanished or overflowed in storage")
        return x,ix,new,old

    def _replace(self,points):
        changes={}
        seen=set()
        for point in points:
            x,ix,new,_=self._position(point)
            require((id(x),ix)not in seen,"Repeated point, including a possible shared weight")
            seen.add((id(x),ix))
            if id(x)not in changes:
                changes[id(x)]=_copy(x)
            changes[id(x)][ix]=new
        return changes

    def replay(self,points=(),*,links=(),inject=None,full=False,verify=False,rtol=0.,atol=0.):
        """Run the changed subgraph. verify checks every value against a full uncached pass."""
        links=tuple(links)
        updates=self._replace(points)
        inject={} if inject is None else inject
        require(type(inject)is dict and min(number(atol),number(rtol))>=0,"Bad interventions or tolerance")
        values,seen,skip=self._run(updates,links,inject,full=full)
        if verify:
            ref=self._run(updates,links,inject,full=True)[0]
            for k,x in values.items():
                a,b=_array(x),_array(ref[k])
                agrees=np.array_equal(a,b) if (not rtol and not atol) or a.dtype.kind!="f" else (
                        np.allclose(a,b,rtol=rtol,atol=atol))
                require(agrees,f"Replay mismatch at {k}. Recapture or use full replay.")
        drift={key:_effect(self._base[key],value) for key,value in values.items()}
        return Trial({key:_copy(v)for key,v in values.items()},seen,skip,drift,verify)

    def rank(self,choices,objective,*,verify_top=0):
        """Predict each group with one reverse pass per objective component.

        The objective receives a dictionary of torch activations and returns a
        scalar or 1-D tensor (larger is better). Score changes are in the actual
        stored direction. Use verify_top=N for exact nonlinear counterfactuals.
        """
        import torch
        require(isinstance(choices,dict) and choices and callable(objective),"Name each group of Points")
        groups={name_ok(k):tuple(v)for k,v in choices.items()}
        n=len(groups)
        as_int(verify_top,"number of confirmations",0,n)
        require(all(groups.values())and not torch.is_inference_mode_enabled(),"Empty group or inference mode")
        with torch.enable_grad():
            # A coefficient per proposal, including group proposals that share some coordinates.
            d=torch.zeros(n,dtype=torch.float64,requires_grad=True)
            updates=defaultdict(list)
            patches={}
            for j,group in enumerate(groups.values()):
                seen=set()
                for point in group:
                    x,ix,new,old=self._position(point)
                    require(_torch(x),"rank needs floating torch parameters")
                    require((id(x),ix)not in seen,"Ambiguous repeated point")
                    seen.add((id(x),ix))
                    updates[id(x)].append((ix,j,new-old))
                    patches[id(x)]=x.detach()
            for key,steps in updates.items():
                t=patches[key]
                # Combine all coordinate contributions with one differentiable
                # scatter per tensor, instead of copying it for each coordinate.
                coords,columns,amounts=zip(*steps)
                ids=torch.tensor(columns,dtype=torch.long)
                coef=d.index_select(0,ids)*torch.tensor(amounts,dtype=d.dtype)
                values=coef.to(device=t.device,dtype=t.dtype)
                if t.ndim:
                    indices=torch.tensor(coords,device=t.device,dtype=torch.long).T
                    patches[key]=t.index_put(tuple(indices.unbind(0)),values,accumulate=True)
                else:
                    patches[key]=t+values.sum()
            # Recompute the graph so a divergent gradient-enabled execution is detected.
            y,_,_=self._run(patches,(),{},full=True,grad=True)
            for k,x in y.items():
                require(np.array_equal(_array(x),_array(self._base[k])),
                        f"Gradient-mode baseline differs at {k}")
            scores=_check(objective(y))
            require(_torch(scores)and scores.ndim<=1 and scores.is_floating_point(),"Use scalar or vector scores")
            old=_array(scores).reshape(-1)
            derivatives=[]
            for v in scores.reshape(-1).unbind():
                g=torch.autograd.grad(v,d,retain_graph=True,allow_unused=True)[0]if v.requires_grad else None
                derivatives.append(_array(_check(g)) if g is not None else np.zeros(n))
            slopes=np.stack(derivatives,axis=1)
        result=[dict(name=k,predicted=slopes[j].tolist(),mean=float(slopes[j].mean()))
                for j,k in enumerate(groups)]
        result.sort(key=lambda row:(-row["mean"],row["name"]))
        for row in result[:verify_top]:
            answer=self.replay(groups[row["name"]],verify=True)
            with torch.no_grad():
                measured=_array(_check(objective(answer.values))).reshape(-1)
            require(measured.shape==old.shape,"Objective width changed")
            actual=measured-old
            row.update(measured=actual.tolist(),max_error=float(np.abs(actual-row["predicted"]).max()),
                       recomputed=list(answer.visited),reused=list(answer.reused))
        return dict(baseline=old.tolist(),reverse_passes=len(old),ranking=result)

    def stage(self,project,points,mapping,*,parent="base",label="Path experiment",limits=None):
        """Bind a verified point intervention to exact stored arrays in a Project.

        mapping[(site, parameter)] names the corresponding tensor in the file.
        Supply all aliases of edited tensors. Links and activation injections
        are not weights and cannot silently enter this export.
        """
        points=tuple(points)
        changes=self._replace(points)
        require(changes,"Empty intervention")
        self.replay(points,verify=True)
        edits={}
        objects={}
        for k,value in self._params.items():
            if id(value)not in changes:
                continue
            require(k in mapping,f"Supply the checkpoint name for {k}")
            name=name_ok(mapping[k])
            require(objects.setdefault(name,id(value))==id(value),"Ambiguous target alias")
            if name not in edits:
                require(np.array_equal(_array(value),project.read(name,parent)),
                        f"Checkpoint weight differs from session at {name}")
                edits[name]=dict(op="scatter",mode="set",target=name,indices=[],value=[])
        for point in points:
            x,ix,new,_=self._position(point)
            for name,owner in objects.items():
                if id(x)==owner:
                    if not ix:
                        edits[name]=dict(op="set",target=name,value=new)
                    else:
                        edits[name]["indices"].append(list(ix))
                        edits[name]["value"].append(new)
        return project.stage(dict(label=label,edits=list(edits.values()),
                             limits={} if limits is None else limits),parent=parent)
