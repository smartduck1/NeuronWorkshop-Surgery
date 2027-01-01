"""Find the first checkpoint, persistent onset and recovery for each case.

A linked chain of hashes is not an evaluation. Reuse measured task losses
for every epoch, optionally verifying them by replay. Evaluate the exact
parent on these same rows even when its own training data was different.
A recombined branch is a sibling, never an invented next epoch. No phone,
optimizer state, deployment or working checkpoint is modified.
"""
import argparse,collections,json
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import load_file
from vision_inputs import read,write,check,digest,sha
import wsp_margintrail as trail
import wsp_paperfit as paper
import wsp_gapfit as gap

def chain(folder,kind):
    check(kind in ['paper','gap'],'unknown trial')
    f='weight' if kind=='paper'else'weights'
    g='rows' if kind=='paper'else'scores'
    path=folder/'plan.json';plan=read(path);identity=digest(path)
    selected=read(folder/'selection.json')
    parent=plan.get('parent');steps=[]
    check(plan.get('epochs',0)>=1,'expected an epoch run')
    for step in range(1,plan['epochs']+1):
        tag='e%03d'%step;card=folder/(tag+'.json');now=read(card)
        w=folder/(tag+'.safetensors');data=folder/(tag+'.npy')
        check(now['plan']==identity and now['epoch']==step and now['file']==w.name,'epoch identity changed')
        check(now['parent']==parent,'broken ancestry')
        check(digest(w)==now[f] and digest(data)==now[g],'changed checkpoint or scores')
        steps.append(dict(name=tag,weight=now[f],previous=parent,observations=now[g],header=digest(card)))
        parent=now[f]
    k=selected.get('epoch')
    check(type(k)is int and 1<=k<=len(steps)and selected==read(folder/(steps[k-1]['name']+'.json')),
          'selection is not an epoch of this run')
    return plan,k,steps

def gaploss(z,y,axis):
    check(z.shape==y.shape and np.isfinite(z).all(),'gap output structure')
    fp=((z>0)&(y==0)).sum(1);fn=((z<=0)&(y==1)).sum(1)
    if axis=='extra':return fp
    if axis=='missed':return fn
    check(axis=='gaps','choose gaps, extra or missed')
    return fp+fn

def paintloss(z,axis):
    check(z.ndim==2 and z.shape[1]==len(paper.KEYS)and np.isfinite(z).all()and z.min()>=0,'invalid paper readout')
    # Use a fixed area rather than the detector's mask area. Empty controls
    # remain testable. Percentages refer to a whole 192 x 64 tile.
    key,scale={'mae':('mae',255.),'residual':('residual',100.),'missed':('lost',100.),
               'damage':('moved',100.),'outside':('off_change',255.)}[axis]
    return z[:,paper.KEYS.index(key)].astype('f8')*(scale/(192*64))

def counts(audit):
    diff=audit['cases']
    def histogram(label):return dict(sorted(collections.Counter(d[label]for d in diff.values()if d[label]is not None).items()))
    return dict(ever_worse=histogram('first_harm'),still_worse=histogram('current_since'),
                recovered=sum(bool(d['recoveries']) for d in diff.values()),
                crossed_multiple_times=sum(bool(d['volatile']) for d in diff.values()))

def summarize(result):
    return dict(final=result['steps'][-1]['base'],onsets=counts(result),root=result['root'])

@torch.inference_mode()
def run(a):
    folder=a.model
    plan,k,steps=chain(folder,a.kind)
    isgap=a.kind=='gap'
    label='bank'if isgap else'data';src='program'if isgap else'script'
    key='weights'if isgap else'weight'
    mod=gap if isgap else paper
    axis=a.axis or ('gaps'if isgap else'mae')
    check(plan[src]==digest(mod.__file__)and plan[label]==digest(a.bank/'plan.json'),'changed evaluator or data')
    check((plan['parent']is None)==(a.parent is None),'supply the exact parent of a child run only')
    known=read(a.bank/'plan.json')
    if isgap:
        x,y=gap.readset(a.bank,'dev')
        table=known['groups']['dev']
        tags=['news'if i<table.get('news',len(x))else'request'for i in range(len(x))]
        ids=[sha(row.tobytes())[:24] for row in x]
        def evaluate(net):return gap.infer(net.to(a.device),x,a.device,plan['batch'])
        def measure(rows):return gaploss(rows,y,axis)
    else:
        x,attrs=paper.dataset(a.bank,'select')
        tags=[r['kind']+'/'+r['language']for r in attrs]
        ids=[r['phrase'][:24] for r in attrs]
        def evaluate(net):
            return paper.evaluate(net.to(a.device,memory_format=torch.channels_last),x,a.device,plan['batch'])
        def measure(rows):return paintloss(rows,axis)
    check(len(set(ids))==len(ids)==len(tags),'repeated input identities')
    def record(name,identity,scores):
        z=measure(scores)
        check(len(z)==len(ids),'incomplete trial')
        return (name,identity,[dict(key=k,group=group,loss=float(loss))for k,group,loss in zip(ids,tags,z,strict=True)])
    series=[]
    if a.parent:
        net,d=mod.branch(a.parent)
        check(plan['parent']==d[key],'wrong parent')
        scores=evaluate(net)
        series.append(record('parent',dict(weight=d[key],header=digest(a.parent/'selection.json'),observations=sha(scores.tobytes())),scores))
    net,_=mod.branch(folder)
    for step in steps:
        f=step['name'];rows=np.load(folder/(f+'.npy'),allow_pickle=False)
        if a.replay:
            net.load_state_dict(load_file(folder/(f+'.safetensors')))
            observed=evaluate(net)
            target=measure(rows);latest=measure(observed)
            delta=float(np.abs(target-latest).max())
            verify=dict(max_loss_delta=delta,observations=sha(observed.tobytes()),changed=int((target!=latest).sum()))
            step=dict(**step,replay=verify)
            check(delta<=a.tolerance,'replay drift '+f+' '+str(delta))
        series.append(record(f,step,rows))
    end=k+(a.parent is not None)
    audit=trail.audit(series,a.threshold,a.slack)
    head=trail.audit(series[:end],a.threshold,a.slack)if end>=2 else None
    payload=dict(program=digest(__file__),engine=digest(trail.__file__),plan=digest(folder/'plan.json'),
           bank=plan[label],axis=axis,kind=a.kind,threshold=a.threshold,slack=a.slack,epoch=k,device=str(a.device),
           replay=a.replay,tolerance=a.tolerance,all_epochs=audit,
           selected=head,summary=summarize(audit),selected_summary=summarize(head)if head else None)
    if a.sibling:
        check(a.parent is not None,'sibling requires a shared parent')
        alternate,choice=mod.branch(a.sibling)
        ref=read(a.sibling/'plan.json')
        check(ref['parent']==plan['parent']==choice['parent']and ref[label]==plan[label],'unrelated proposal')
        scores=evaluate(alternate)
        step=record('sibling',dict(weight=choice[key],header=digest(a.sibling/'selection.json'),
                      observations=sha(scores.tobytes())),scores)
        payload['sibling']=trail.audit([series[0],step],a.threshold,a.slack)
        payload['selected_to_sibling']=trail.audit([series[end-1],step],a.threshold,a.slack)
    write(a.out,payload)
    for name in ['selected','all_epochs','sibling','selected_to_sibling']:
        if payload.get(name):
            r=payload[name];last=r['steps'][-1]
            print(name,last['name'],last['base']['events'],counts(r)['still_worse'])
    print('lineage',payload['summary']['root'],'artifact',digest(a.out))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('kind',choices=['paper','gap'])
    for name in ('bank','model','out'):p.add_argument(name,type=Path)
    p.add_argument('--parent',type=Path);p.add_argument('--sibling',type=Path)
    p.add_argument('--axis');p.add_argument('--threshold',type=float,required=True)
    p.add_argument('--slack',type=float,default=0.)
    p.add_argument('--replay',action='store_true');p.add_argument('--tolerance',type=float,default=0.)
    p.add_argument('--cuda',action='store_true');a=p.parse_args()
    check(np.isfinite(a.tolerance)and a.tolerance>=0,'bad tolerance')
    torch.set_num_threads(2);a.device=torch.device('cuda:0'if a.cuda else'cpu')
    run(a)
