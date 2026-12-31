"""Measure actual products of local linear maps across any named route.

The map under test may represent a full dense layer, a stored pair of
low-rank factors or one visit in a shared circuit. All results pertain to
the specified linear path. An unmodeled gate, residual or branch can change
the result in the running network. Always test the original forward pass.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .common import as_int,keys,name_ok,number,require


def _norm(x):
    scale=float(np.max(np.abs(x)))
    if not scale:return 0.
    return number(scale*float(np.sqrt(np.sum((x/scale)**2))),"path norm")


def coupling(outgoing,source_values,incoming,destination_values):
    """Compose two thin SVDs exactly, retaining every nonzero singular direction.

    output_gain is ||B A||_F / ||A||_F. energy_fraction divides its square by
    B's maximum squared gain. isotropic_ratio compares transmitted power to
    the power obtained on average after randomly rotating the middle space.
    """
    a,b=np.asarray(source_values,dtype=np.float64),np.asarray(destination_values,dtype=np.float64)
    u,v=np.asarray(outgoing,dtype=np.float64),np.asarray(incoming,dtype=np.float64)
    require(a.ndim==b.ndim==1 and u.ndim==v.ndim==2 and a.size==u.shape[1] and
            b.size==v.shape[0] and u.shape[0]==v.shape[1] and min(a.size,b.size,u.shape[0])>0,
            "Incompatible thin factorizations")
    require(np.isfinite(a).all()and np.isfinite(b).all()and np.min(a)>=0 and np.min(b)>=0,
            "Expected nonnegative singular values")
    sa,sb=_norm(a),_norm(b)
    if not sa or not sb:
        return dict(composed_frobenius=0.,output_gain=0.,energy_fraction=0.,isotropic_ratio=None)
    projected=(((b/sb)[:,None]*(v@u))*(a/sa)[None,:])
    overlap=_norm(projected)
    gain=number(overlap*sb)
    fraction=number((gain/float(b.max()))**2)
    require(fraction<=1.00001,"Singular directions are not orthonormal")
    return dict(composed_frobenius=number(sa*gain),output_gain=gain,
                energy_fraction=min(1.,fraction),isotropic_ratio=number(u.shape[0]*overlap**2))


def _matrix(x):
    x=np.asarray(x)
    require(x.dtype.kind in "iuf" and x.ndim==2 and min(x.shape)>0 and np.isfinite(x).all(),
            "Supply a nonempty, finite real matrix")
    return np.asarray(x,dtype=np.float64)


@dataclass(frozen=True)
class LinearMap:
    """An orthogonal factorization, stored as (output axes, gains, input axes)."""
    left: np.ndarray
    values: np.ndarray
    right: np.ndarray

    @classmethod
    def dense(cls, weight, *, gain=1., transpose=False):
        w=_matrix(weight)
        require(type(transpose)is bool,"Use a boolean orientation")
        return cls(*np.linalg.svd(number(gain)*(w.T if transpose else w),full_matrices=False))

    @classmethod
    def factored(cls, b, a, *, gain=1., transpose=False):
        """Factor the thin core, avoiding construction of an output-by-input matrix."""
        a,b=_matrix(a),_matrix(b)
        require(b.shape[1]==a.shape[0] and type(transpose)is bool,"Incompatible factor pair")
        l,t=np.linalg.qr(b,mode="reduced")
        r,h=np.linalg.qr(a.T,mode="reduced")
        u,s,v=np.linalg.svd((t@h.T)*number(gain),full_matrices=False)
        left,right=l@u,v@r.T
        return cls(right.T,s,left.T)if transpose else cls(left,s,right)

    def into(self,reader):
        return coupling(self.left,self.values,reader.right,reader.values)


def _log_product(factors):
    if any(x==0 for x in factors):return None
    return sum(math.log2(float(x))for x in factors)


def route(maps,visits):
    """Measure every prefix of a route, including repeated visits to the same map.

    Report base-2 log norms as well as physical gains to keep very long paths
    interpretable. The traversal never assumes a shape match implies a connection.
    """
    require(type(visits)in(list,tuple) and 1<=len(visits)<=4096 and
            all(name_ok(k) in maps and isinstance(maps[k],LinearMap) for k in visits),
            "Supply an ordered list of known map names")
    rows=[]
    first=maps[visits[0]]
    prior=None
    core=None
    bound=None
    for i,k in enumerate(visits):
        block=maps[k]
        sv=block.values
        require(sv.ndim==1 and sv.size and np.isfinite(sv).all() and np.min(sv)>=0 and
                block.left.shape[1]==sv.size==block.right.shape[0],"Invalid factorization")
        local=None if i==0 else prior.into(block)
        top=float(sv.max())
        scaled=sv/top if top else sv
        if i==0:
            # Avoid a large diagonal workspace for the first visit.
            new=scaled
            local_scale=_norm(sv)
            power=math.log2(local_scale) if local_scale else None
            bound=power
        else:
            overlap=block.right@prior.left
            new=scaled[:,None]*(overlap*core[None,:]if core.ndim==1 else overlap@core)
            fraction=_norm(new)*top
            power=power+math.log2(fraction) if fraction and power is not None else None
            bound=bound+math.log2(top) if top and bound is not None else None
        n=_norm(new)
        core=new/n if n else new
        log_gain=power
        amplitude=0. if power is None else (2.**power if -1074<=power<1024 else None)
        relative=0. if power is None else min(1.,2.**(power-bound))
        rows.append(dict(step=i,operator=k,visit=visits[:i+1].count(k),pair=local,
                         prefix_frobenius=amplitude,log2_frobenius=log_gain,
                         fraction_of_bound=relative,zero_on_path=power is None))
        prior=block
    return dict(input_width=first.right.shape[1],output_width=prior.left.shape[0],
                steps=rows,final=rows[-1],
                note="Only the supplied linear path is represented. Verify the real forward pass and behavior separately.")


def analyze(project,revision,plan,*,max_elements=1<<24,max_rank=4096):
    """Read named checkpoint matrices or low-rank pairs and compare specified paths."""
    keys(plan,["maps","routes"])
    as_int(max_elements,"parameter limit",1)
    as_int(max_rank,"rank limit",1)
    require(type(plan["maps"])is dict and type(plan["routes"])is list and plan["routes"],
            "Define maps by name and list the routes")
    project.verify_base()
    project.ledger.path(revision)
    maps={}
    used=0
    for key,spec in plan["maps"].items():
        name_ok(key)
        full="weight" in spec
        names=["weight"]if full else ["B","A"]
        keys(spec,names,["transpose","gain"])
        shapes=[project.model.slot(spec[n]).shape for n in names]
        require(all(len(s)==2 and min(s)>0 for s in shapes),"Choose 2D matrices")
        used+=sum(math.prod(s)for s in shapes)
        rank=min(shapes[0]) if full else min(*shapes[0],*shapes[1])
        require(used<=max_elements and rank<=max_rank,"Use smaller maps or thin factors")
        fn=LinearMap.dense if full else LinearMap.factored
        maps[key]=fn(*(project.read(spec[n],revision) for n in names),
                     transpose=spec.get("transpose",False),gain=spec.get("gain",1.))
    reports=[route(maps,visits)for visits in plan["routes"]]
    project.verify_base()
    return dict(base=project.base_id,revision=revision,routes=reports)
