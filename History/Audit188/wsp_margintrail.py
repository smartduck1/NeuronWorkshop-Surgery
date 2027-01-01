"""Track continuous regressions across immutable model checkpoints.

A different answer is not itself a loss. Supply a task loss (smaller is better),
an independent group and stable IDs. The tool reports new failures, severity
even on cases already failing, recoveries, oscillation and the onset of the
current regression. Missing results are unknown and never receive zero error.
"""
from pathlib import Path
import argparse,collections,math,json,statistics
from vision_inputs import check,read,write,digest,sha

def stable(v):
    return sha(json.dumps(v,ensure_ascii=False,sort_keys=True,allow_nan=False,separators=(',',':')).encode())

def validate(rows):
    out={}
    for s in rows:
        k=s['key'];loss=s['loss']
        check(isinstance(k,str) and k and k not in out,'missing or duplicate identity')
        check(type(loss)in (int,float)and math.isfinite(loss)and loss>=0 or loss is None,'invalid loss')
        check(type(s['group'])is str and s['group'],'need a group')
        out[k]=s
    check(len(out)>0,'empty trial')
    return out

def event(x,y,threshold,slack):
    if x is None or y is None:
        return 'missing'if y is None and x is not None else 'reappeared'if x is None and y is not None else 'unobserved'
    if x<=threshold<y:return 'regressed'
    if y<=threshold<x:return 'repaired'
    if y-x>slack:return 'worse_failing'if y>threshold else 'worse_passing'
    if x-y>slack:return 'better_failing'if y>threshold else 'better_passing'
    return 'stable'

def describe(before,after,threshold,slack):
    counts=collections.Counter(event(a,b,threshold,slack) for a,b in zip(before,after,strict=True))
    pairs=[(a,b)for a,b in zip(before,after,strict=True)if a is not None and b is not None]
    delta=[b-a for a,b in pairs]
    return dict(n=len(before),events=counts,comparable=len(delta),missing=[before.count(None),after.count(None)],
        passed=[sum(x<=threshold for x in z if x is not None)for z in (before,after)],
        paired_mean=[statistics.fmean(row)for row in zip(*pairs)]if pairs else None,
        mean_change=statistics.fmean(delta)if delta else None,
        largest_increase=max([0.,*delta]),largest_decrease=max([0.,*[-x for x in delta]]),
        harmful=sum(t>slack for t in delta),helpful=sum(t<-slack for t in delta))

def audit(series,threshold,slack):
    check(len(series)>=2 and len({e[0]for e in series})==len(series),'need distinct checkpoints')
    check(all(math.isfinite(x) and x>=0 for x in (threshold,slack)),'invalid tolerance')
    steps=[];parent=None;values={};tags={};index=None
    for name,source,lines in series:
        now=validate(lines)
        if index is None:
            index=sorted(now);tags={k:now[k]['group']for k in index}
            values={k:[]for k in index}
        check(sorted(now)==index and all(now[k]['group']==tags[k]for k in index),'identity drift')
        for k in index: values[k].append(now[k]['loss'])
        card=dict(name=name,source=source,parent=parent,losses=stable([[k,tags[k],now[k]['loss']]for k in index]))
        parent=stable(card)
        steps.append(dict(**card,digest=parent))
    groups=collections.defaultdict(list)
    for k in index:groups[tags[k]].append(k)
    def outcome(indices,i,j):
        return describe([values[k][i] for k in indices],[values[k][j]for k in indices],threshold,slack)
    for i in range(1,len(steps)):
        steps[i]['step']=outcome(index,i-1,i)
        steps[i]['base']=outcome(index,0,i)
    diff={}
    for k,v in values.items():
        edges=[event(u,w,threshold,slack)for u,w in zip(v,v[1:])]
        if all(t=='stable'for t in edges)and event(v[0],v[-1],threshold,slack)=='stable':continue
        trouble=[event(v[0],a,threshold,slack)in ('regressed','worse_failing','worse_passing','missing')for a in v]
        last=len(v)-1
        while last>0 and trouble[last-1]:last-=1
        diff[k]=dict(group=tags[k],loss=v,changes=edges,
            first_harm=next((i for i,t in enumerate(trouble)if t),None),
            current_since=last if trouble[-1]else None,net=event(v[0],v[-1],threshold,slack),
            recoveries=[i for i in range(1,len(v))if trouble[i-1]and not trouble[i]],
            volatile=sum(t in ('regressed','repaired')for t in edges)>1)
    return dict(steps=steps,groups={k:outcome(v,0,-1)for k,v in groups.items()},cases=diff,
        policy=dict(max_error=threshold,slack=slack,missing='excluded from paired means, counted separately'),
        root=parent)

def axis(path):
    plan=read(path/'plan.json')
    meta=read(path/'meta.json')
    check(meta['sha']==digest(path/'cases.bin'),'mask digest changed')
    check(plan['size']==len(meta['rows']),'bank length')
    a=[];b=[]
    def loss(field,target):
        if field=='null':return None
        value=float(field);check(math.isfinite(value),'nonfinite angle')
        return abs(math.degrees(math.atan(value))-target)
    src=digest(path/'meta.json')
    for i,(r,line)in enumerate(zip(meta['rows'],(path/'output.tsv').read_text().splitlines(),strict=True)):
        check(i==r['index'],'case order')
        old,new,_,_,_=line.split('\t')
        for table,value in [(a,old),(b,new)]:
            table.append(dict(key=src[:16]+'-'+str(i),group=r['style']+'/'+r['language'],loss=loss(value,r['angle'])))
    return a,b,dict(input=src,before=plan['before'],after=plan['trial'],output=digest(path/'output.tsv'),driver=plan['driver'])

def angular(roots):
    runs=[]
    for root in roots:
        base=[];trial=[];sources=[]
        folders=[root] if (root/'output.tsv').is_file()else sorted(p for p in root.iterdir()if (p/'output.tsv').is_file())
        check(folders,'no completed runs')
        for d in folders:
            a,b,meta=axis(d)
            sources.append(meta);base.extend(a);trial.extend(b)
        check(len({(s['driver'],s['before'],s['after'])for s in sources})==1,'mixed source')
        if not runs:runs.append(('reference',sources[0]['before'],base))
        check(sources[0]['before']==runs[0][1]and validate(base)==validate(runs[0][2]),'baseline changed')
        runs.append((root.name,sources,trial))
    return runs

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('inputs',type=Path,nargs='+')
    p.add_argument('--axis',action='store_true')
    p.add_argument('--threshold',type=float,required=True)
    p.add_argument('--slack',type=float,default=0.)
    a=p.parse_args()
    if a.axis:data=angular(a.inputs)
    else:data=[(f.stem,digest(f),read(f)['rows'])for f in a.inputs]
    result=audit(data,a.threshold,a.slack)
    write(a.out,dict(program=digest(__file__),**result))
    for step in result['steps'][1:]:print(step['name'],step['base'])
if __name__=='__main__':main()
