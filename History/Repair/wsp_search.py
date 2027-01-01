"""Plan additional counterfactual coda tests. Rank measured repairs separately from proposals."""
from pathlib import Path
import argparse
import itertools
import json
from wsp_coda import LAYERS,GROUPS,parts
from wsp_deck import sha,write
from wsp_verdict import require,read,batch
from wsp_review import review

PRIMARY=["python12","binary2","stars1","reverse2","table2","stars2"]
GUARDS=["gcd2","hand1","keys2","ballot0b"]
def coordinates(name):
    if name=="base" or name=="orig":raise ValueError("different non-coda backbone")
    by_layer=parts(name)
    return tuple(int(g in by_layer.get(i,())) for i in LAYERS for g in GROUPS)
def normalize(bits):
    require(len(bits)==36 and all(x in [0,1] for x in bits),"binary layer vector required")
    segments=[]
    for name,items in itertools.groupby(LAYERS,lambda i:"".join(k for j,k in enumerate(GROUPS) if bits[(i-28)*3+j])):
        span=list(items)
        if name:segments.append(name+str(span[0])+("to"+str(span[-1]) if len(span)>1 else ""))
    return "_".join(segments) or "full"

def observations(root,sources):
    path=root/"suites/screen.json"
    rows=read(path)
    require([x["id"] for x in rows[:10]]==PRIMARY+GUARDS,"invalid screen order")
    out={}
    for source in sources:
        for receipt in sorted((root/source).glob("*/receipt.json")):
            f=receipt.parent
            cfg=read(f/"config.json")
            name=f.name[2:]
            require(cfg["suite"]==sha(path) and cfg["weights"][name+".safetensors"]==read(root/"recipes"/(name+".json"))["sha256"],"screen drift")
            run=batch(f,cfg,rows)
            val={c["id"]:int(review(c,run[c["id"]]["answer"],"length" if run[c["id"]]["status"]=="incomplete" else "stop")[0]) for c in rows}
            require(name not in out or out[name]==val,"repeated screen drift")
            out[name]=val
    require({"orig","base","full"}<=out.keys(),"missing controls")
    return out

def rank(data):
    target=[k for k,x in data["full"].items() if x]
    results=[]
    for name,r in data.items():
        good=[k for k in r if r[k]]
        gained=[k for k in good if k not in target]
        lost=[k for k in target if not r[k]]
        miss=[k for k in PRIMARY if not r[k]]
        guards=[k for k in GUARDS if not r[k]]
        size=99 if name in ("orig","base") else sum(coordinates(name))
        results.append(dict(name=name,score=len(good),gained=gained,lost=lost,missing=miss,guard_misses=guards,swaps=size,
            restores=bool(r["python12"]),retains_all=not miss and not lost))
    return sorted(results,key=lambda r:(not r["restores"],len(r["missing"]),len(r["lost"]),len(r["guard_misses"]),-r["score"],r["swaps"],r["name"]))

def propose(data,count=10,seed=41237):
    import numpy as np
    require(0<count<=50,"invalid batch size")
    rng=np.random.default_rng(seed)
    x={k:coordinates(k) for k in sorted(data) if k not in ("orig","base")}
    require(len(x)>=4,"need screening data")
    keys=list(data["full"])
    required=[j for j,k in enumerate(keys) if k in PRIMARY or data["full"][k]]
    train=np.asarray(list(x.values()),dtype=float)
    labels=np.asarray([[data[k][q] for q in keys] for k in x],dtype=float)
    # Local single reversions, repairs recombined by union or XOR, and diverse masked edits.
    candidates=set()
    pool=sorted(set(x.values()))
    for left in pool:
        for j in range(36):
            v=list(left);v[j]^=1;candidates.add(tuple(v))
        for right in pool:
            candidates.add(tuple(a|b for a,b in zip(left,right)))
            candidates.add(tuple(a^b for a,b in zip(left,right)))
    for _ in range(4200):
        v=rng.random(36)<rng.uniform(.025,.52)
        candidates.add(tuple(map(int,v)))
    candidates=sorted(candidates-set(pool))
    z=np.asarray(candidates,dtype=float)
    def kernel(a,b):
        dist=np.maximum(0,a.sum(axis=1)[:,None]+b.sum(axis=1)[None,:]-2*a@b.T)
        return .55*np.exp(-dist/4)+.45*np.exp(-dist/17)
    k=kernel(train,train)+np.eye(len(x))*.06
    cross=kernel(z,train)
    m=np.linalg.solve(k,cross.T).T
    # These are ranking signals only, never probabilities or test results.
    avg=labels.mean(axis=0)
    pred=np.clip(avg+m@(labels-avg),0,1)
    uncertainty=np.sqrt(np.maximum(0,1-(m*cross).sum(axis=1)))
    objective=pred[:,required].mean(axis=1)+.85*pred[:,:6].min(axis=1)+.30*pred[:,0]+.20*pred[:,6:10].mean(axis=1)-.004*z.sum(axis=1)
    selected=[]
    diversity=np.zeros(len(candidates))
    for i in range(count):
        weight=.16 if i%3 else .48
        values=objective+weight*uncertainty-.48*diversity
        j=int(np.argmax(values))
        selected.append(dict(name=normalize(candidates[j]),estimated_weakest=keys[int(np.argmin(pred[j,:6]))],rank_signal=round(float(values[j]),5)))
        objective[j]=-1e9
        diversity=np.maximum(diversity,kernel(z,z[j:j+1]).ravel())
    return selected

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources",nargs="+")
    p.add_argument("--count",type=int,default=10)
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    data=observations(Path.cwd(),args.sources)
    known=rank(data)
    proposals=propose(data,args.count) if args.count else []
    if args.out:write(args.out,dict(measured=known,proposed=proposals))
    print([(x["name"],x["missing"],x["lost"]) for x in known[:5]])
    print([x["name"] for x in proposals])
