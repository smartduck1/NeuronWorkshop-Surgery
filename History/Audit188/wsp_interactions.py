"""Exact effects of simultaneous edits on the same examples.

One row per subset of edits. Index is a bit mask, bit zero represents the
first named edit. Higher loss is worse. Positive effects mean an improvement.
Refuse missing, reordered, repeated or incomparable observations.
"""
import argparse,math,json,collections
from pathlib import Path
import numpy as np
from vision_inputs import check,digest,read,write,sha

def finite(data):
    x=np.array(data,dtype='f8')
    check(x.ndim==2 and x.shape[1]>0 and x.shape[0]>=2 and x.shape[0].bit_count()==1,'complete edit cube required')
    check(np.isfinite(x).all(),'nonfinite observations')
    return x

def exact(data):
    x=finite(data)
    n=len(x).bit_length()-1
    check(1<=n<=12,'at most 12 edits in exhaustive mode')
    # Marginal improvement in every ordering. Each stratum has equal
    # weight regardless of how many coalitions of that size exist.
    main=np.zeros((n,x.shape[1]))
    pair=np.zeros((n,n,x.shape[1]))
    for i in range(n):
        a=1<<i
        for m in range(len(x)):
            if m&a:continue
            main[i]+=(x[m]-x[m|a])/(n*math.comb(n-1,m.bit_count()))
            for j in range(i):
                b=1<<j
                if m&b:continue
                # Positive when i is more valuable with j than without.
                pair[i,j]+=(x[m|b]-x[m|a|b]-x[m]+x[m|a])/((n-1)*math.comb(n-2,m.bit_count()))
    pair+=pair.transpose(1,0,2).copy()
    check(np.allclose(main.sum(0),x[0]-x[-1],rtol=1e-8,atol=1e-9),'effects do not reconcile')
    return main,pair

def partitions(groups):
    g=np.array(list(groups),dtype=str)
    check(len(g)>0 and np.all(g!=''),'invalid group ID')
    return g,np.unique(g,return_inverse=True)

def paired(values,groups,slack,draws=1800,seed=529404):
    v=np.asarray(values,dtype='f8')
    g,(names,ix)=partitions(groups)
    check(v.shape==g.shape and np.isfinite(v).all(),'group mismatch or missing effect')
    check(math.isfinite(slack)and slack>=0,'invalid tolerance')
    means=np.bincount(ix,v)/np.bincount(ix)
    interval=None
    if len(means)>1 and draws:
        rand=np.random.default_rng(seed)
        q=np.concatenate([means[rand.integers(0,len(means),(min(draws-i,120),len(means)))].mean(1)for i in range(0,draws,120)])
        interval=np.percentile(q,[2.5,97.5]).tolist()
    return dict(scenes=len(means),cases=len(v),helped=int((v>slack).sum()),harmed=int((v< -slack).sum()),
                stable=int((np.abs(v)<=slack).sum()),scene_wins=int((means>slack).sum()),scene_losses=int((means< -slack).sum()),
                mean=float(v.mean()),balanced=float(means.mean()),interval=interval)

def compare(loss,names,ids,groups,slack=0.):
    x=finite(loss)
    check(len(names)==len(set(names)) and len(x)==1<<len(names)and all(isinstance(k,str)and k for k in names),'bad edit names')
    check(len(ids)==len(set(ids))==len(groups)==x.shape[1],'duplicate or inconsistent case identities')
    v,p=exact(x)
    n=len(names);full=len(x)-1
    metrics=[];interactions=[]
    for i,name in enumerate(names):
        drop=full^(1<<i)
        marginal=x[0]-x[1<<i]
        last=x[drop]-x[full]
        metrics.append(dict(edit=name,shapley=paired(v[i],groups,slack),
             alone=paired(marginal,groups,slack,0),last=paired(last,groups,slack,0),
             reversals=int((((marginal>slack)&(last< -slack))|((marginal< -slack)&(last>slack))).sum())))
        for j in range(i):
            interactions.append(dict(a=names[j],b=name,gain=paired(p[i,j],groups,slack,0)))
    bycase=[]
    for j,key in enumerate(ids):
        vals=v[:,j];at=int(np.argmax(vals));risk=int(np.argmin(vals));best=int(x[:,j].argmin())
        bycase.append(dict(key=key,group=groups[j],before=float(x[0,j]),after=float(x[-1,j]),
             gain=float(x[0,j]-x[-1,j]),support=names[at] if vals[at]>slack else None,
             risk=names[risk] if vals[risk]<-slack else None,effects=vals.tolist(),
             best_observed=best,headroom=float(x[-1,j]-x[best,j])))
    # A case-wise oracle is diagnostic only. Never use this to route a live example.
    return dict(policy=dict(names=names,slack=slack,positive='lower loss',
            inference='paired, equal weight per group. Percentile bootstrap is descriptive, unadjusted for selection.',
            warning='Local intervention effects. No causal statement outside these weights and inputs. Per-case oracle is unavailable in deployment.'),
          overall=paired(x[0]-x[-1],groups,slack),per_edit=metrics,
          interactions=sorted(interactions,key=lambda r:-abs(r['gain']['balanced'])),cases=bycase)

def from_runs(spec):
    d=read(spec);names=d['edits'];events=d['trials']
    check(len(names)in range(1,13)and len(events)==1<<len(names),'require every subset')
    rows=[None]*len(events)
    ids=groups=None;root=None
    for e in events:
        m=e['mask'];file=spec.parent/e['file']
        check(type(m)is int and 0<=m<len(rows)and rows[m]is None,'duplicate or invalid mask')
        check(digest(file)==e['sha256'],'changed trial')
        entry=read(file)
        check(entry['mask']==m and entry['base']==d['base']and entry['edits']==names,'different experiment')
        r=entry['cases'];keys=[c['key']for c in r];labels=[c['group']for c in r]
        if ids is None:ids,groups=keys,labels
        check(keys==ids and labels==groups,'reordered or missing examples')
        check(all(type(c['loss'])in(int,float)and c['loss']>=0 for c in r),'bad loss')
        rows[m]=[c['loss']for c in r]
    return dict(input=digest(spec),script=digest(__file__),result=compare(rows,names,ids,groups,d.get('slack',0.)))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();write(a.output,from_runs(a.manifest))
