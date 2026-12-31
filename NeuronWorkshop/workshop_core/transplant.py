"""Transfer dense or gated feed-forward channels, including their outgoing connections.

All paths and names are explicit. No inference hook, donor model or source log
is needed to run a baked checkpoint. An activation match suggests a pairing.
It never supplies evidence that a task improved.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import numpy as np

from .common import as_int, digest, keys, load, name_ok, number, require, sha
from .edits import numeric,edit_tensor,Inputs
from .formats import open_model


def _matrix(x,what="calibration"):
    a=numeric(x,np.float64)
    require(a.ndim==2 and min(a.shape)>0,f"Expected a finite 2-D {what} array")
    return a


def _indices(values,n):
    require(isinstance(values,(list,tuple)) and values,"Choose at least one channel")
    result=[as_int(v,"channel",maximum=n-1)for v in values]
    require(len(result)==len(set(result)),"A channel occurs more than once")
    return result


def _basis(x,y,ridge):
    x,y=_matrix(x),_matrix(y)
    require(len(x)==len(y) and len(x)>=2,"Pair corresponding calibration samples")
    if not ridge:
        a,_,rank,s=np.linalg.lstsq(x,y,rcond=None)
    else:
        u,s,vh=np.linalg.svd(x,full_matrices=False)
        a=(vh.T*(s/(s*s+ridge)))@(u.T@y)
        rank=np.count_nonzero(s>np.finfo(float).eps*max(x.shape)*s.max())
    require(rank>0,"Calibration samples span no directions")
    return a,dict(samples=len(x),input_width=x.shape[1],output_width=y.shape[1],
                  rank=int(rank),rms=float(np.sqrt(np.mean((x@a-y)**2))))


@dataclass(frozen=True)
class Alignment:
    """Right-multiplying maps, before the donor block and after it."""
    incoming:np.ndarray
    outgoing:np.ndarray
    diagnostics:dict

    @classmethod
    def fit(cls,host_in,donor_in,donor_out,host_out,*,ridge=1.e-5):
        """Fit two linear maps on paired training activations.

        Input and output samples may come from separate training captures.
        Reserve distinct samples for evaluating any resulting checkpoint.
        """
        require(number(ridge)>=0,"Invalid ridge coefficient")
        a,di=_basis(host_in,donor_in,ridge)
        b,do=_basis(donor_out,host_out,ridge)
        return cls(a,b,dict(incoming=di,outgoing=do,ridge=ridge))

    def error(self,host_in,donor_in,donor_out,host_out):
        """Measure both fitted maps on another set of paired observations."""
        def rms(x,y,m):
            z=_matrix(x)@m
            y=_matrix(y)
            require(y.shape==z.shape,"Mismatched observation pairs")
            return float(np.sqrt(np.mean((z-y)**2)))
        return dict(incoming=rms(host_in,donor_in,self.incoming),
                    outgoing=rms(donor_out,host_out,self.outgoing))


def _activation(tag,x):
    if tag=="linear":
        return x
    if tag=="relu":
        return np.maximum(x,0.)
    if tag=="silu":
        return x*np.exp(-np.logaddexp(0.,-x))
    if tag=="gelu":
        return x*.5*(1.+np.vectorize(math.erf,otypes=[float])(x/np.sqrt(2.)))
    if tag=="gelu_tanh":
        return x*.5*(1.+np.tanh(np.sqrt(2./np.pi)*(x+.044715*x**3)))
    require(tag=="tanh","Unknown activation")
    return np.tanh(x)


class Pair:
    """Named input rows, optional gate rows and output columns of a feed-forward block.

    Matrix orientation defaults to [out, in]. Identify any transposed storage by
    its role (up, down or gate). Biases belong to up and gate only. The shared
    output bias and the rest of the network are deliberately left in place.
    """
    def __init__(self,state,spec):
        keys(spec,["up","down","activation"],["gate","bias","gate_bias","transpose"],label="block")
        self.tag=spec["activation"]
        _activation(self.tag,np.ones(1))
        self.roles={k:name_ok(v)for k,v in spec.items()if k not in ("activation","transpose")}
        require(len(set(self.roles.values()))==len(self.roles),"Shared roles require an explicit custom map")
        require("gate"in self.roles or "gate_bias"not in self.roles,"Orphan gate bias")
        flip=spec.get("transpose",[])
        require(type(flip)is list and set(flip)<=self.roles.keys()&{"up","down","gate"} and
                len(flip)==len(set(flip)),"Bad transpose roles")
        self.flipped=set(flip)
        self.weights={}
        for role,name in self.roles.items():
            x=state[name] if not callable(state) else state(name)
            a=numeric(x,np.float64)
            self.weights[role]=a.T if role in self.flipped else a
        w=self.weights
        require(w["up"].ndim==w["down"].ndim==2,"Expect input and output matrices")
        self.width,self.input=w["up"].shape
        self.output=w["down"].shape[0]
        require(min(self.width,self.input,self.output)>0 and w["down"].shape[1]==self.width,
                "Incompatible channel widths")
        for key in ["bias","gate_bias","gate"]:
            if key in w:
                want=w["up"].shape if key=="gate" else (self.width,)
                require(w[key].shape==want,"Incompatible bias or gate shape")
        self.spec=spec.copy()

    def hidden(self,x,channels=None):
        """Evaluate hidden responses on two-dimensional host or donor rows."""
        x=_matrix(x)
        idx=slice(None) if channels is None else _indices(channels,self.width)
        require(x.shape[1]==self.input,"Wrong block input width")
        w=self.weights
        up=x@w["up"][idx].T
        if "bias"in w:
            up+=w["bias"][idx]
        if "gate"not in w:
            return _activation(self.tag,up)
        gate=x@w["gate"][idx].T
        if "gate_bias" in w:
            gate+=w["gate_bias"][idx]
        return up*_activation(self.tag,gate)

    def output_on(self,x):
        return self.hidden(x)@self.weights["down"].T

    def _compatible(self,other):
        require(isinstance(other,Pair) and self.tag==other.tag and self.roles.keys()==other.roles.keys(),
                "Align activations, gates and incoming biases explicitly before moving channels")

    def suggest(self,donor,host_rows,donor_rows,*,sources=None,targets=None,count=1,
                min_similarity=0.,min_margin=0.,max_pairs=4_000_000):
        """Greedy, unique, positive response matches on paired data.

        The score is cosine similarity of centered activations. A constant
        feature or an unobserved channel cannot receive a match. Use a channel
        subset for very wide layers.
        """
        self._compatible(donor)
        src=list(range(donor.width))if sources is None else _indices(sources,donor.width)
        dst=list(range(self.width))if targets is None else _indices(targets,self.width)
        as_int(count,"match count",1,min(len(src),len(dst)))
        require(0<=number(min_similarity)<=1 and 0<=number(min_margin)<=2 and
                len(src)*len(dst)<=as_int(max_pairs,"pair limit",1),"Narrow the search or adjust the threshold")
        a,b=self.hidden(host_rows,dst),donor.hidden(donor_rows,src)
        require(len(a)==len(b)and len(a)>2,"Pair at least three activation observations")
        def normalized(x):
            require(np.isfinite(x).all(),"Nonfinite activation")
            absolute=np.max(np.abs(x),axis=0)
            scaled=np.divide(x,absolute,out=np.zeros_like(x),where=absolute>0)
            # Even a perfectly constant array can acquire tiny nonzero residuals
            # when subtracting its rounded mean. Do not normalize that noise.
            active=np.ptp(scaled,axis=0)>np.finfo(float).eps*max(len(x),32)
            rows=scaled-scaled.mean(axis=0)
            scale=np.linalg.norm(rows,axis=0)
            return np.divide(rows,scale,out=np.zeros_like(rows),where=(scale>0)&active)
        scores=normalized(a).T@normalized(b)
        require(np.isfinite(scores).all(),"Activation match overflow")
        chosen=[]
        # A nonnegative margin requires a mutual row and column maximum.
        # Evaluate the margin before consuming a slot. An ambiguous top match
        # must never starve a lower-scoring but identifiable connection.
        maxima=(scores>=scores.max(axis=1,keepdims=True))&(scores>=scores.max(axis=0,keepdims=True))
        rows,cols=np.where(maxima&(scores>0)&(scores>=min_similarity))
        row2=np.partition(scores,-2,axis=1)[:,-2]if len(src)>1 else np.zeros(len(dst))
        col2=np.partition(scores,-2,axis=0)[-2,:]if len(dst)>1 else np.zeros(len(src))
        gaps=scores[rows,cols]-np.maximum(0.,np.maximum(row2[rows],col2[cols]))
        valid=np.nonzero(gaps>=min_margin)[0]
        order=valid[np.argsort(-scores[rows[valid],cols[valid]],kind="stable")]
        used_rows,used_cols=set(),set()
        for index in order:
            i,j=int(rows[index]),int(cols[index])
            if i in used_rows or j in used_cols:continue
            chosen.append(dict(target=dst[i],source=src[j],similarity=min(1.,float(scores[i,j])),
                               margin=float(gaps[index])))
            used_rows.add(i)
            used_cols.add(j)
            if len(chosen)==count:break
        return chosen

    def graft(self,donor,sources,*,targets=None,alignment=None,strength=1.,gain=1.):
        """Return replacement arrays keyed by host checkpoint name.

        targets=None physically widens this block. In that case use a native
        architecture exporter and ArchiveProject. Otherwise replace paired
        channels in place in the returned arrays. Strength interpolates each
        connection, not the nonlinear block output. Gain scales donor outputs.
        """
        self._compatible(donor)
        src=_indices(sources,donor.width)
        dst=None if targets is None else _indices(targets,self.width)
        require(dst is None or len(dst)==len(src),"Pair each incoming channel with one host location")
        require(0<number(strength)<=1 and number(gain)!=0,"Use 0 < strength <= 1 and a nonzero output gain")
        require(dst is not None or strength==1,"Use gain for appended channels")
        if alignment is not None:
            require(isinstance(alignment,Alignment),"Expected an Alignment")
            a,b=_matrix(alignment.incoming),_matrix(alignment.outgoing)
            require(a.shape==(self.input,donor.input) and b.shape==(donor.output,self.output),
                    "Incorrect alignment widths")
        else:
            require((self.input,self.output)==(donor.input,donor.output),
                    "Supply paired input and output maps for different widths")
        result={}
        for role,x in self.weights.items():
            is_out=role=="down"
            base=x.T if is_out else x
            wire=(donor.weights[role].T if is_out else donor.weights[role])[src]
            if alignment is not None:
                if is_out:
                    wire=wire@b
                elif role in ("up","gate"):
                    wire=wire@a.T
            if is_out:
                wire=wire*gain
            if dst is None:
                changed=np.concatenate([base,wire],axis=0)
            else:
                changed=base.copy()
                changed[dst]=wire if strength==1 else base[dst]*(1-strength)+strength*wire
            changed=changed.T if is_out else changed
            require(np.isfinite(changed).all(),"Graft overflow")
            result[self.roles[role]]=changed.T.copy()if role in self.flipped else changed.copy()
        return result


def _prepare_map(data):
    if data is None or isinstance(data,Alignment):
        return data
    if "incoming"in data:
        keys(data,["incoming","outgoing"])
        return Alignment(_matrix(data["incoming"]),_matrix(data["outgoing"]),{})
    keys(data,["host_in","donor_in","donor_out","host_out"],["ridge"])
    return Alignment.fit(**data)


def stage_graft(project,donor,plan,*,parent="base",trusted=False,source_dir=None):
    """Stage multiple blocks as one all-or-nothing, same-shape native revision.

    Alignment and guard data are in-memory arrays or lists. A JSON plan may
    reference NPY/NPZ arrays using the same relative file syntax as stage.
    Guard limits compare actual post-storage outputs on provided samples.
    """
    root=Path(source_dir or Path.cwd()).resolve(strict=True)
    if isinstance(plan,(str,Path)):
        path=Path(plan)
        root=path.resolve(strict=True).parent
        plan=load(path)
    keys(plan,["pairs"],["label","limits","exclude"],label="graft plan")
    pairs=plan["pairs"]
    require(type(pairs)is list and pairs,"No graft sites")
    source=open_model(donor,trusted=trusted)
    snapshot=source.snapshot()
    sid=digest(snapshot)
    reader=Inputs(root,trusted=trusted)
    record=[]
    edits=[]
    visited=set()
    limits=plan.get("limits",{"erased":0,"collateral":0})
    cache=project.overlay(parent)
    for entry in pairs:
        keys(entry,["host","donor","sources","targets"],
             ["alignment","strength","gain","guard"],label="graft")
        host=Pair(lambda key:project.model.slot(key).decode(cache.resolve(key)),entry["host"])
        give=Pair(source.read,entry["donor"])
        require(visited.isdisjoint(host.roles.values()),"Two grafts use the same host weight")
        visited.update(host.roles.values())
        mapping=entry.get("alignment")
        if isinstance(mapping,dict):
            mapping={k:v if k=="ridge"else reader.read(v,np.float64)for k,v in mapping.items()}
        align=_prepare_map(mapping)
        result=host.graft(give,entry["sources"],targets=entry["targets"],alignment=align,
                         strength=entry.get("strength",1.),gain=entry.get("gain",1.))
        restored={}
        guard=entry.get("guard")
        moved=[]
        for name,value in result.items():
            slot=project.model.slot(name)
            old=cache.resolve(name)
            before=slot.decode(old)
            if np.array_equal(before,value):
                restored[name]=before
                continue
            op=dict(op="set",target=name,value=value,label="graft "+sid[:16])
            # Round using the exact destination codec before interpreting guard responses.
            if guard is not None:
                packed,_=edit_tensor(slot,old,[op],reader,limits)
                restored[name]=slot.decode(packed)
            edits.append(op)
            moved.append(name)
        require(moved,"No grafted connection changed")
        test=None
        if guard is not None:
            keys(guard,["inputs","max_abs"])
            cap=number(guard["max_abs"])
            data=_matrix(reader.read(guard["inputs"],np.float64))
            newer=Pair(restored,entry["host"])
            gap=newer.output_on(data)-host.output_on(data)
            peak=float(np.abs(gap).max())
            require(np.isfinite(gap).all() and peak<=cap,"Protected block output changed beyond its limit")
            test=dict(max_abs=peak,limit=cap,samples=len(data))
        record.append(dict(host=entry["host"],donor=entry["donor"],sources=entry["sources"],
                           targets=entry["targets"],strength=entry.get("strength",1.),
                           gain=entry.get("gain",1.),tensors=moved,guard=test,
                           alignment=None if align is None else dict(fit=align.diagnostics,
                                incoming=sha(np.ascontiguousarray(align.incoming).tobytes()),
                                outgoing=sha(np.ascontiguousarray(align.outgoing).tobytes()))))
    require(snapshot==source.snapshot(),"Donor changed while wiring")
    reader.verify()
    revision=project.stage(dict(edits=edits,label=plan.get("label","Donor "+sid[:16]),
                                limits=limits,exclude=plan.get("exclude",[])),parent=parent)
    return dict(revision=revision,parent=parent,donor_id=sid,pairs=record)
