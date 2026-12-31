"""Compare a shared direction screen and independent dense evaluations on one CPU.

Run from the extracted source with python examples/compare_sweeps.py.
This measures a synthetic path. Preserve the printed sizes and thread count
when reporting results. No model accuracy or production speed claim follows.
"""
from pathlib import Path
import sys
import os

if __name__=="__main__":
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    for key in ("MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS"):
        os.environ[key]="1"

import argparse
import hashlib
import json
import time
import statistics

import numpy as np

from workshop_core.path_sweep import predict


def compare(width=384, cases=12, count=97, depth=7, repetitions=3, *, activation="linear", seed=208817):
    if min(width,cases,count,depth,repetitions)<1 or width<5:raise ValueError("Invalid dimensions")
    g=np.random.default_rng(seed)
    weights=g.normal(size=(width,width))/np.sqrt(width)
    head=g.normal(size=(11,width))/np.sqrt(width)
    inputs=g.normal(size=(cases,width))
    layers=[dict(weight="shared",activation=activation,transpose=bool(i%2))for i in range(depth)]
    layers.append(dict(weight="head"))
    values=weights[3,1]+np.linspace(-.7,.9,count)

    def baseline():
        outputs=[]
        for value in np.r_[weights[3,1],values]:
            w=weights.copy()
            w[3,1]=value
            x=inputs
            for i in range(depth):
                x=x@(w if i%2 else w.T)
                if activation=="relu":x=np.maximum(x,0.)
                elif activation=="tanh":x=np.tanh(x)
                elif activation!="linear":raise ValueError(activation)
            outputs.append(x@head.T)
        return np.stack(outputs)

    def shared():
        edits=[dict(target="shared",index=[3,1],values=values)]
        return predict(dict(shared=weights,head=head),layers,inputs,edits,max_rank=10,tolerance=1e-10)

    before=hashlib.sha256(weights.tobytes()).hexdigest()
    baseline()
    shared()
    times={"direct":[],"screen":[]}
    results={}
    for i in range(repetitions):
        methods=[("direct",baseline),("screen",shared)]
        if i%2:methods.reverse()
        for name,fn in methods:
            start=time.perf_counter()
            results[name]=fn()
            times[name].append(time.perf_counter()-start)
    direct,out=results["direct"],results["screen"]
    error=np.max(np.abs(out["scores"]-direct),axis=-1)
    changed=direct.argmax(2)!=direct[0].argmax(1)
    wrong=int(np.count_nonzero(direct.argmax(2)!=out["labels"]))
    bounds=int(np.count_nonzero(out["estimates"]<error))
    after=hashlib.sha256(weights.tobytes()).hexdigest()
    if wrong or bounds or before!=after:raise RuntimeError((wrong,bounds,before==after))
    stats={name:statistics.median(values)*1000 for name,values in times.items()}
    return dict(seed=seed,width=width,depth=depth,activation=activation,candidates=count,cases=cases,
                changes_vs_original=int(np.sum(changed)),decision_mismatches=wrong,
                max_score_difference=float(error.max()),residual_estimate_violations=bounds,
                repeated_in_full=out["profile"]["repeated_in_full"],ranks=[a["maps"]for a in out["layers"]],
                median_ms=stats,ratio=stats["direct"]/stats["screen"],seconds=times)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width",type=int,default=384)
    parser.add_argument("--cases",type=int,default=12)
    parser.add_argument("--count",type=int,default=97)
    parser.add_argument("--depth",type=int,default=7)
    parser.add_argument("--repetitions",type=int,default=3)
    args=parser.parse_args()
    print(json.dumps([compare(**vars(args),activation=a)for a in ("linear","relu","tanh")],indent=2))
