"""Exhaust the live layer-group switches in a parent/child checkpoint.

The partial edits are in-memory only. A directory of hash-bound switch masks,
layer names and paired quality witnesses is sufficient to reconstruct the run.
Layer attribution always compares all variants on the identical inputs and
marginalizes every other switch. This never deploys the best per-case choice.
"""
import argparse,json,math,time,sys,collections
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import load_file,save_file
from vision_inputs import read,write,digest,check,sha
from wsp_interactions import compare,paired
import wsp_interactions as effects
import wsp_paperfit as paper
import wsp_gapfit as gap

def bundle(kind,root):
    module=paper if kind=='paper'else gap
    net,card=module.branch(root)
    weight=card['weight'if kind=='paper'else'weights']
    check(read(root/'plan.json')['script'if kind=='paper'else'program']==digest(module.__file__),'engine mismatch')
    return net.eval(),weight

def group(kind,k):
    names=k.split('.')
    return '.'.join(names[:2]if kind=='gap'and names[0]=='blocks'else names[:1])

def changes(kind,x,y):
    a=x.state_dict();b=y.state_dict()
    check(list(a)==list(b),'different tensors')
    groups={};density={}
    for k in a:
        check(a[k].shape==b[k].shape and a[k].dtype==b[k].dtype,'incompatible tensor')
        if not a[k].is_floating_point():continue
        check(torch.isfinite(a[k]).all()and torch.isfinite(b[k]).all(),'nonfinite tensor')
        old=a[k].double();new=b[k].double()
        delta=new-old
        if not torch.count_nonzero(delta):continue
        name=group(kind,k)
        groups.setdefault(name,[]).append(k)
        aa=float(old.square().sum());bb=float(new.square().sum());dd=float(delta.square().sum())
        units=delta.numel()
        s=delta.square().flatten().sort(descending=True).values.cumsum(0)
        density[k]=dict(group=name,values=units,nonzero=int(new.count_nonzero()),
                moved=int(delta.count_nonzero()),l2=math.sqrt(dd),relative=math.sqrt(dd/aa)if aa else None,
                energy90=int(torch.searchsorted(s,.9*dd))+1 if dd else 0,
                cosine=float((old*new).sum())/math.sqrt(aa*bb)if aa*bb else None)
    check(0<len(groups)<=9,'empty or too many groups')
    return groups,density

def apply(net,groups,mask,prev,a,b):
    check(type(mask)is int and 0<=mask<1<<len(groups),'invalid mask')
    # Load normalization state alongside its own convolution. Avoid transferring
    # unchanged tensors between tests. No optimizer and no writes to a parent.
    with torch.no_grad():
        state=net.state_dict()
        for i,keys in enumerate(groups.values()):
            if (mask^prev)&(1<<i):
                src=b if mask&(1<<i) else a
                for k in keys:state[k].copy_(src[k])

def subset(x,meta,count):
    if not count:return np.arange(len(x))
    check(0<count<=len(x),'bad sample size')
    # Order is frozen without looking at a score.
    return np.array(sorted(np.random.default_rng(731809).choice(len(x),count,False)))

def setup(a):
    left,parent=bundle(a.kind,a.parent)
    right,child=bundle(a.kind,a.child)
    plan=read(a.child/'plan.json')
    check(parent==plan['parent'],'not a direct edit of this model')
    groups,density=changes(a.kind,left,right)
    if a.kind=='paper':
        x,metadata=paper.dataset(a.bank,'select')
        ids=subset(x,metadata,a.count)
        x=x[torch.from_numpy(ids)]
        rows=[dict(key=str(i),group=metadata[i].get('scene',metadata[i]['phrase']),
                   style=metadata[i]['kind'],language=metadata[i]['language'])for i in ids]
        def evaluate(net):
            return paper.evaluate(net,x,a.device,a.batch)
    else:
        x,y=gap.readset(a.bank,'dev')
        ids=subset(x,None,a.count);x=x[ids];y=y[ids]
        rows=[dict(key=str(i),group=str(i),style='sentence',language='ko')for i in ids]
        def evaluate(net):
            z=gap.infer(net,x,a.device,a.batch)
            fp=(z>0)&(y==0);fn=(z<=0)&(y==1)
            n=(y>=0).sum(1)
            return np.stack([fp.sum(1),fn.sum(1),n],1).astype('f')
    detail=dict(program=digest(__file__),engine=digest((paper if a.kind=='paper'else gap).__file__),
           parent=parent,child=child,kind=a.kind,groups=groups,order=list(groups),
           inputs=digest(a.bank/'plan.json'),rows=rows,density=density,batch=a.batch,
           bank='select' if a.kind=='paper' else 'dev',purpose='exploration only',
           switches=1<<len(groups))
    return detail,left,right,evaluate

def run(a):
    info,left,right,evaluate=setup(a)
    out=a.out
    if not out.exists():
        out.mkdir(exist_ok=False);write(out/'plan.json',info)
    check(read(out/'plan.json')==info,'program, data, weights or grouping changed')
    plan=digest(out/'plan.json')
    groups=info['groups'];limit=info['switches']
    print('testing',limit,'combinations',info['order'],len(info['rows']),'inputs',flush=True)
    m=left.to(a.device)
    if a.kind=='paper':m=m.to(memory_format=torch.channels_last)
    t=time.monotonic()
    base={k:v.detach().clone()for k,v in m.state_dict().items()}
    other=right.to(a.device).state_dict()
    prev=0;records={}
    # Gray code changes one group between consecutive interventions.
    for n in range(limit):
        mask=n^(n>>1);p=out/('m%04d.npy'%mask);card=p.with_suffix('.json')
        if card.exists():
            r=read(card);check(r['plan']==plan and r['mask']==mask and digest(p)==r['result'],'stale resume')
        else:
            apply(m,groups,mask,prev,base,other);prev=mask
            scores=evaluate(m)
            check(np.isfinite(scores).all()and scores.shape[0]==len(info['rows']),'nonfinite output')
            with p.open('xb')as f:np.save(f,scores,allow_pickle=False)
            r=dict(mask=mask,plan=plan,result=digest(p))
            write(card,r)
            if a.pause:time.sleep(a.pause)
        records[str(mask)]=digest(card)
        if n%4==0:print(n,mask,round(time.monotonic()-t,2),flush=True)
    write(out/'complete.json',dict(manifest=plan,masks=records))
    analyze(out)

def assemble(out):
    info=read(out/'plan.json');done=read(out/'complete.json')
    check(done['manifest']==digest(out/'plan.json')and len(done['masks'])==info['switches'],'incomplete')
    rows=[]
    for mask in range(info['switches']):
        f=out/('m%04d.npy'%mask);card=f.with_suffix('.json')
        check(digest(card)==done['masks'][str(mask)],'mask card changed')
        r=read(card)
        check(r['mask']==mask and r['plan']==done['manifest']and r['result']==digest(f),'switched identities')
        rows.append(np.load(f,allow_pickle=False))
    return info,np.asarray(rows,dtype='f8')

def losses(kind,z):
    safe=lambda a,b:a/np.maximum(b,1)
    if kind=='gap':
        additions,misses,total=z.transpose(2,0,1)
        return {'all':additions+misses,'add':additions,'miss':misses,'sentence':((additions+misses)>0).astype('f')}
    v=dict(zip(paper.KEYS,z.transpose(2,0,1),strict=True))
    # Use a fixed per-tile area to avoid giving a single faint stroke or
    # an empty mask an unstable denominator. Units are average levels (0..255)
    # and the area in percent of the whole tile, not of the predicted edit.
    area=64.*192.
    background=v['off_change']*(255./area)
    missed=v['lost']*(100./area)
    residue=v['residual']*(100./area)
    damage=v['moved']*(100./area)
    mae=v['mae']*(255./area)
    return {'all':mae,'residual':residue,'missed':missed,'damage':damage,'outside':background}

def analyze(out):
    info,z=assemble(out)
    ids=[q['key']for q in info['rows']];groups=[q['group']for q in info['rows']]
    names=info['order'];kind=info['kind']
    result={}
    for k,x in losses(kind,z).items():
        eps=0. if kind=='gap'else .05
        p=compare(x,names,ids,groups,eps)
        print(k,'per-edit '+str([(t['edit'],round(t['shapley']['balanced'],4))for t in p['per_edit']]),flush=True)
        print('full',p['overall']['helped'],p['overall']['harmed'],round(p['overall']['balanced'],4),
              'best subset',int(np.argmin(x.mean(1))),flush=True)
        path=out/('effects-'+k+'.json')
        write(path,p)
        result[k]=dict(effects=digest(path),overall=p['overall'],subsets=[float(v)for v in x.mean(1)],
            interactions=p['interactions'][:3],style={})
        for label in sorted(set(e['style']for e in info['rows'])):
            ii=[j for j,q in enumerate(info['rows'])if q['style']==label]
            result[k]['style'][label]=paired(x[0,ii]-x[-1,ii],[groups[j]for j in ii],eps,0)
    write(out/'effect-map.json',dict(run=digest(out/'complete.json'),script=digest(effects.__file__),
          order=names,metrics=result,units='gap errors' if kind=='gap'else'all and outside in average intensity, other columns in percent of tile area'))

def materialize(a):
    info,z=assemble(a.out)
    check(a.dest is not None,'set --dest for an immutable proposal')
    left,x=bundle(info['kind'],a.parent);right,y=bundle(info['kind'],a.child)
    check(info['parent']==x and info['child']==y and info['kind']==a.kind,'different weights')
    groups,density=changes(a.kind,left,right)
    check(list(groups)==info['order']and groups==info['groups'],'switch order mismatch')
    apply(left,groups,a.mask,0,left.state_dict(),right.state_dict())
    a.dest.mkdir(exist_ok=False)
    f=a.dest/'proposal.safetensors'
    save_file({k:v.contiguous()for k,v in left.state_dict().items()},f)
    write(a.dest/'proposal.json',dict(script=digest(__file__),experiment=digest(a.out/'complete.json'),kind=a.kind,
         parent=x,child=y,mask=a.mask,active=[k for i,k in enumerate(groups)if a.mask&(1<<i)],
         sha256=digest(f),status='proposal only, no deployment or reference change'))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('kind',choices=('paper','gap'));p.add_argument('bank',type=Path)
    p.add_argument('parent',type=Path);p.add_argument('child',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--cuda',action='store_true');p.add_argument('--batch',type=int,default=48)
    p.add_argument('--count',type=int,default=0);p.add_argument('--pause',type=float,default=.0)
    p.add_argument('--mask',type=int);p.add_argument('--dest',type=Path)
    a=p.parse_args();a.device=torch.device('cuda:0'if a.cuda else 'cpu')
    torch.set_num_threads(2)
    if a.mask is None:run(a)
    else:materialize(a)
