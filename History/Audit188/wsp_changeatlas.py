"""Build a self-contained, read-only HTML report of multiple layer sweeps and checkpoint histories.

Load only your own trusted checkpoints. The report embeds numerical outcomes, group labels,
layer names, model hashes and pseudonymous IDs. Never put personal data in cohort names.
"""
import argparse, base64, hashlib, json, re, math
from pathlib import Path
import numpy as np
from vision_inputs import read,write,digest,check,sha
from wsp_margintrail import stable,event

HERE=Path(__file__).resolve().parent

def cohort(s):
    check(isinstance(s,str)and 0<len(s)<=90 and s.isprintable(),'bad label')
    return s

def pseudonym(root,k):
    return sha((root+'\0'+str(k)).encode())[:16]

def measurements(matrix,floor,slack):
    """Paired measurements against the parent. Count a crossing even inside the dead band."""
    x=np.asarray(matrix,dtype=np.float64)
    check(x.ndim==2 and min(x.shape)>0 and np.all(np.isfinite(x)) and x.min()>=0,'invalid loss matrix')
    check(all(math.isfinite(t)and t>=0 for t in (floor,slack)),'bad thresholds')
    delta=x[0]-x
    fixed=(x[0]>floor)&(x<=floor)
    broke=(x[0]<=floor)&(x>floor)
    result=[]
    for m,y in enumerate(x):
        g=delta[m]
        h=(g>slack)|fixed[m]
        b=(g< -slack)|broke[m]
        result.append(dict(mask=m,helped=int(h.sum()),harmed=int(b.sum()),repaired=int(fixed[m].sum()),
            regressed=int(broke[m].sum()),meanGain=float(g.mean()),worst=float(min(0.,g.min())),meanLoss=float(y.mean())))
    return result

def nondominated(rows):
    """Prefer more repaired cases and mean gain, fewer new failures and fewer affected cases for the worse."""
    vec=np.array([[a['repaired'],-a['regressed'],-a['harmed'],a['meanGain']]for a in rows],dtype=float)
    check(np.all(np.isfinite(vec)),'bad values')
    return [v['mask']for v,x in zip(rows,vec)if not np.any(np.all(vec>=x,1)&np.any(vec>x,1))]

def sweep(label,folder):
    import wsp_recompose as r
    info,z=r.assemble(folder)
    check(info['program']==digest(r.__file__),'use the scoring version recorded by this sweep')
    kind=info['kind'];names=info['order'];density=info['density']
    check(kind in ('paper','gap')and 1<=len(names)<=12 and len(names)==len(set(names))and set(names)==set(info['groups']),'invalid switch list')
    check(len(set(r['key']for r in info['rows']))==len(info['rows']),'duplicate row key')
    # This report counts independent items. Refuse repeated source groups.
    check(len(set(r['group']for r in info['rows']))==len(info['rows']),'correlated rows require grouping before comparison')
    check(z.shape[:2]==(1<<len(names),len(info['rows']))and np.isfinite(z).all(),'missing observations')
    metric='all'
    x=np.ascontiguousarray(r.losses(kind,z)[metric],dtype='<f8')
    threshold,eps=(10.,.25) if kind=='paper'else (0.,0.)
    rows=measurements(x,threshold,eps)
    groups=[]
    for i,k in enumerate(names):
        tensors=[v for v in density.values()if v['group']==k]
        check(tensors and all(0<=v['energy90']<=v['moved']<=v['values']for v in tensors),'invalid density')
        groups.append(dict(name=cohort(k),values=sum(v['values']for v in tensors),moved=sum(v['moved']for v in tensors),
            e90=sum(v['energy90']for v in tensors),tensors=len(tensors)))
    root=digest(folder/'complete.json')
    ids=[[pseudonym(root,r['key']),cohort(r['language']),cohort(r['style'])]for r in info['rows']]
    check(len({r[0]for r in ids})==len(ids),'display collision')
    return dict(label=cohort(label),kind=kind,ids=ids,rows=rows,groups=groups,parent=info['parent'],child=info['child'],
        fingerprint=root,frontier=nondominated(rows),threshold=threshold,eps=eps,
        values=base64.b64encode(x.tobytes()).decode('ascii'))

def history(label,source):
    payload=read(source)
    audit=payload['all_epochs'];policy=audit['policy'];parent=None;steps=[]
    threshold=policy['max_error'];eps=policy['slack']
    for p in audit['steps']:
        core={k:p[k]for k in ('name','parent','losses','source')}
        check(p['parent']==parent and stable(core)==p['digest'],'broken checkpoint chain')
        parent=p['digest'];total=p.get('base',{})
        steps.append(dict(name=cohort(p['name']),weight=p['source']['weight'],helped=total.get('helpful',0),harmed=total.get('harmful',0),
            failures=total.get('events',{}).get('regressed',0),repaired=total.get('events',{}).get('repaired',0)))
    check(len(steps)>=2 and audit['root']==parent==payload['summary']['root'],'missing or changed history root')
    check(0<payload['epoch']<len(steps)and payload['selected']['root']==audit['steps'][payload['epoch']]['digest'],'selection not on path')
    records=[]
    for k,c in audit['cases'].items():
        y=c['loss']
        check(len(y)==len(steps)and all(v is None or type(v)in (int,float) and math.isfinite(v)and v>=0 for v in y),'bad observation')
        check([event(a,b,threshold,eps)for a,b in zip(y,y[1:])]==c['changes'],'timeline altered')
        harms=[event(y[0],v,threshold,eps)in ('regressed','worse_failing','worse_passing','missing')for v in y]
        first=next((i for i,h in enumerate(harms)if h),None)
        start=next((i+1 for i in reversed(range(len(y)))if not harms[i]),0)if harms[-1]else None
        check(c['first_harm']==first and c['current_since']==start and c['net']==event(y[0],y[-1],threshold,eps),'onset changed')
        records.append([pseudonym(parent,k),cohort(c['group']),first,start,y,c['net']])
    check(len(set(s[0]for s in records))==len(records),'case id collision')
    records.sort(key=lambda a:(a[3]is None, a[2]is None, (a[4][0] or 0)-(a[4][-1]or 0),a[0]))
    return dict(label=cohort(label),threshold=threshold,eps=eps,kind=payload['kind'],root=parent,fingerprint=digest(source),
        n=audit['steps'][1]['base']['n'],selected=payload['epoch'],steps=steps,cases=records)

def pack_json(data):
    return json.dumps(data,ensure_ascii=True,allow_nan=False,separators=(',',':')).replace('<',r'\u003c').replace('>',r'\u003e').replace('&',r'\u0026')

def render(folder,data):
    template=HERE/'atlas_template.html'
    layout=template.read_text(encoding='utf8')
    check(layout.count('@@DATA@@')==1,'report template')
    folder.mkdir(exist_ok=False,parents=True)
    page=folder/'index.html'
    with page.open('x',encoding='utf8',newline='\n')as fp:fp.write(layout.replace('@@DATA@@',pack_json(data)))
    write(folder/'report.json',dict(version=1,template=digest(template),program=digest(__file__),html=digest(page),
        sweeps=[{k:v for k,v in s.items()if k not in ('values','ids')}for s in data['sweeps']],
        traces=[{k:v for k,v in t.items()if k!='cases'} for t in data['traces']]))
    print('Built',page.name,'bytes',page.stat().st_size,'SHA-256',digest(page))

def main(a):
    def parse(value):
        name,sep,path=value.partition('=')
        check(sep and name and path,'needs Label=path')
        return name,Path(path)
    data=dict(sweeps=[sweep(*parse(k))for k in a.sweep],traces=[history(*parse(k))for k in a.trace])
    for section in data.values():check(len({a['label']for a in section})==len(section),'duplicate experiment label')
    for s in data['sweeps']:print(s['label'],len(s['ids']),s['rows'][-1])
    for t in data['traces']:print(t['label'],t['n'],len(t['cases']),'changed trajectories')
    render(a.dest,data)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('dest',type=Path)
    p.add_argument('--sweep',action='append',required=True,metavar='Label=folder')
    p.add_argument('--trace',action='append',required=True,metavar='Label=file')
    main(p.parse_args())
