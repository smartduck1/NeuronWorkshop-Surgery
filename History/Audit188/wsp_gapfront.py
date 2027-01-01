"""Non-destructive, domain-constrained search between two spacing checkpoints.

Explore only development inputs. Keep domains separate, record actual per-gap
outcomes, and choose one set of weights before even opening held sentences.
An overlap angle or a changed string is never a success criterion.
"""
import argparse,json,time,collections
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import save_file
from vision_inputs import read,write,digest,check
import wsp_gapfit as g
import wsp_recompose as r
import wsp_gapcodec as codec

def apply(model,groups,coeff,base,target):
    check(len(groups)==len(coeff)and all(0<=w<=1 and np.isfinite(w)for w in coeff),'invalid interpolation')
    state=model.state_dict()
    with torch.no_grad():
        for key,t in zip(groups,coeff,strict=True):
            for k in groups[key]:
                # Only floating point tensors appear in the switch set.
                state[k].copy_(base[k] if t==0 else target[k] if t==1 else torch.lerp(base[k],target[k],t))

def recipes(n):
    names=list(n)
    seen=set()
    for mask in [0,(1<<len(n))-1]:
        vals=(float(mask>0),)*len(n)
        seen.add(vals);yield vals
    for mask in range(len(n)):
        coeff=tuple(float(i==mask)for i in range(len(n)))
        if coeff not in seen:yield coeff;seen.add(coeff)
    # A head can trade extra splits for missed ones. Scan the base and
    # output layer at different strength from the residual blocks.
    for depth in (len(n)-1,max(1,len(n)//2),1):
        for scale in (.125,.25,.375,.5,.625,.75,.875,1.):
            for final in (0.,scale*.5,scale):
                v=tuple(final if k=='head'else scale if i<depth else scale*.25 for i,k in enumerate(names))
                if v not in seen:yield v;seen.add(v)
    # Each branch can also contribute as an isolated residual, without
    # assuming the score is monotone along the path.
    for j in range(len(n)):
        for step in (.25,.5,.75):
            for floor in (0.,.25,.5):
                v=tuple(step if i==j else floor for i in range(len(n)))
                if v not in seen:yield v;seen.add(v)

def run(a):
    setup,switch=r.assemble(a.cube)
    m,base=r.bundle('gap',a.parent)
    other,child=r.bundle('gap',a.child)
    groups,density=r.changes('gap',m,other)
    check(setup['kind']=='gap'and setup['parent']==base and setup['child']==child and
           digest(a.bank/'plan.json')==setup['inputs'] and list(groups)==setup['order'],'unbound search')
    x,y=codec.readset(a.bank,'dev');h=read(a.bank/'plan.json')['groups']['dev']['news']
    check(len(setup['rows'])==len(x)and 0<h<len(x),'incomplete domain panel')
    model=m.to(a.device);s1={k:v.clone()for k,v in model.state_dict().items()};s2=other.to(a.device).state_dict()
    out=a.out;out.mkdir(exist_ok=False)
    paths=list(recipes(groups))
    write(out/'plan.json',dict(program=digest(g.__file__),search=digest(__file__),codec=digest(codec.__file__),
            parent=base,endpoint=child,width=m.width,bank=setup['inputs'],experiment=digest(a.cube/'complete.json'),
            weights=paths,keys=list(groups),selection='do not increase either error count on news, keep whole sentences. Then minimize short errors, prefer news, then exact sentences.'))
    metric=[];t=time.monotonic();truth=y==1;mask=y>=0
    for i,c in enumerate(paths):
        apply(model,groups,c,s1,s2)
        z=g.infer(model,x,a.device,192)
        check(np.isfinite(z).all(),'invalid scores')
        # Verify both endpoints against the full earlier intervention.
        if i<2:
            fp=((z>0)&(y==0)).sum(1);fn=((z<=0)&(y==1)).sum(1)
            check(np.array_equal(np.stack([fp,fn],1),switch[0 if i==0 else -1,:,:2]),'endpoint drift')
        news=g.metric(z[:h],y[:h]);cmd=g.metric(z[h:],y[h:])
        row=dict(i=i,coefficient=c,news=news,short=cmd)
        metric.append(row)
        if i%24==0:print(i,len(paths),round(time.monotonic()-t,1),flush=True)
        if a.rest:time.sleep(a.rest)
    def ok(row):
        ref=metric[0]['news'];u=row['news']
        return u['fp']<=ref['fp']and u['fn']<=ref['fn']and u['exact']>=ref['exact']
    def key(row):
        cmd=row['short'];news=row['news']
        return (cmd['fp']+cmd['fn'],news['fp']+news['fn'],-cmd['exact'],-news['exact'],row['i'])
    eligible=[m for m in metric if ok(m)]
    best=min(eligible,key=key)
    write(out/'search.json',dict(rows=metric,eligible=[v['i']for v in eligible],chosen=best['i']))
    apply(model,groups,best['coefficient'],s1,s2)
    z=g.infer(model,x,a.device,192)
    check(g.metric(z[:h],y[:h])==best['news']and g.metric(z[h:],y[h:])==best['short'],'replay mismatch')
    file=out/'mix.safetensors'
    save_file({k:v.detach().cpu().contiguous() for k,v in model.state_dict().items()},file)
    with(out/'mix.npy').open('xb')as f:np.save(f,z,allow_pickle=False)
    write(out/'selection.json',dict(parent=base,source=child,search=digest(out/'search.json'),index=best['i'],
        weights=digest(file),file=file.name,plan=digest(out/'plan.json'),scores=digest(out/'mix.npy'),
        metrics=g.metric(z,y),coefficients=best['coefficient']))
    for v in [metric[0],metric[1],best]:
        print(v['i'],v['coefficient'],[(d['fp'],d['fn'],d['exact'])for d in (v['news'],v['short'])])
    print('eligible',len(eligible),'of',len(metric))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('bank','cube','parent','child','out'):p.add_argument(key,type=Path)
    p.add_argument('--cuda',action='store_true');p.add_argument('--rest',type=float,default=.15)
    a=p.parse_args();a.device=torch.device('cuda:0'if a.cuda else'cpu')
    torch.set_num_threads(2);run(a)
