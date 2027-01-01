"""Local-only, restartable teacher-guided search over Dory's actual weight directions."""
from pathlib import Path
import json,sys,os,hashlib,time,random,math,shutil,contextlib,argparse,tempfile,signal
from freeze import sha
HERE=Path(__file__).resolve().parent
TOOLS=HERE.parent if (HERE.parent/'wsp_live_surgery.py').exists() else (Path(__file__).resolve().parent.parent)
sys.path.extend([str(TOOLS),str(TOOLS/'lab190_live'),str(TOOLS/'lab189_chain')])
from wsp_live_surgery import decision,immutable,digest,need
VERSION=1
def read(p):return json.loads(Path(p).read_bytes())
def fingerprint(root):
    return {k:sha(root/k)for k in ['bank.npz','calibration.safetensors','cache.safetensors','early.safetensors','depth2.safetensors','copies/sources.json']} | {f.name:sha(f)for f in [HERE/n for n in ['surgery.py','wide.py','pilot.py']]}
@contextlib.contextmanager
def lock(dest):
    """A kernel lock is released even after a crash."""
    f=(dest/'writer.lock').open('a+b')
    try:
        f.seek(0)
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield
    finally:f.close()

def journal(folder):
    prev=None;head=None;rows=[]
    for i,file in enumerate(sorted(folder.glob('step-*.json'))):
        event=read(file)
        need(file.name==f'step-{i:07}.json' and event['step']==i and event['previous']==prev and event['parent']==head and event['run']==sha(folder/'plan.json'),'broken lineage')
        cp=event.get('checkpoint')
        if cp:
            need(cp['file']==f"accepted-{i:07}.safetensors" and sha(folder/cp['file'])==cp['sha'],'changed checkpoint')
            head=i
        prev=sha(file);rows.append(event)
    return rows

def as_rows(scores):
    return [dict(id=f'{tag}.{i}',tokenizer='digit-id',context='validation-v1',rubric='single digit',prompt_ids=[j,i],ids=[p],answer=str(p),ok=ok,stop='stop',free=True)
      for j,tag in enumerate(['sight','hearing']) for i,(p,ok) in enumerate(zip(scores[tag]['pred'],scores[tag]['ok']))]

def evaluate(parent,trial,health):
    verdict=decision(as_rows(parent),as_rows(trial),require_gain=False)
    why=health['flags'].copy()
    if verdict['missing']:why.append('lost recognition inputs')
    for k in ('sight','hearing'):
        if trial[k]['coverage']<9 or trial[k]['accuracy']<.55:why.append('collapsed '+k)
    for k,minimum in [('drawing',15),('speech',22)]:
        a=trial[k]
        if a['peak']>2. or a['snr']<max(minimum,parent[k]['snr']-.25) or a['rank']<2:why.append('weak '+k)
    better=bool(verdict['gains']) or all(trial[k]['snr']>=parent[k]['snr'] for k in ('drawing','speech'))and any(trial[k]['snr']>parent[k]['snr']+.1 for k in ('drawing','speech'))
    if not better:why.append('no material gain')
    return dict(accepted=not why,reasons=why,gains=verdict['gains'],losses=verdict['missing'])

def recipe(i,seed,champion):
    rng=random.Random(seed*1000003+i)
    # Probe deliberate controls before the teacher starts proposing refinements.
    c=dict(amp=1.,ridge=.02,sharp=24.,width=256,interaction=.65,control='donor',seed=seed)
    if i in (0,1,2,3):return dict(c,control=['donor','random','shuffled','identity'][i])
    if i%9==0:return dict(c,control='random',seed=rng.randrange(1,1000000))
    if i%5==0 or champion is None:
        return dict(c,amp=10**rng.uniform(-.55,.6),ridge=10**rng.uniform(-2.7,-.15),sharp=rng.choice([18.,22.,26.,30.]),width=rng.choice([160,192,224,256]),interaction=rng.uniform(.3,.84))
    c.update(champion)
    for field in rng.sample(['amp','ridge','sharp','interaction'],rng.choice([1,2])):
        lo,hi={'amp':(.22,5.),'ridge':(.001,.95),'sharp':(17.,32.),'interaction':(.28,.88)}[field]
        c[field]=min(hi,max(lo,c[field]*math.exp(rng.uniform(-.55,.55))))
    return c

def pieces(w):
    return {k:(v[:,7168:] if k=='down_proj.weight' else v[7168:]).contiguous()for k,v in w.items()}
def write_tensors(path,tensors):
    from safetensors.torch import save_file
    f=path.with_suffix('.partial')
    if f.exists():f.unlink()
    save_file(tensors,f)
    with f.open('rb+')as handle:os.fsync(handle.fileno())
    if path.exists():need(sha(path)==sha(f),'incomplete checkpoint conflict')
    else:os.link(f,path)
    f.unlink()
    return dict(file=path.name,sha=sha(path))
def load_graft(b,path):
    from safetensors.torch import load_file
    import torch
    ext=load_file(path,device=str(b.h.device))
    need(ext.keys()==b.base.keys(),'partial graft')
    return {k:torch.cat((v,ext[k]),1 if k=='down_proj.weight' else 0)for k,v in b.base.items()}

class Coach:
    def __init__(self,b):
        from surgery import collapse
        self.b=b;self.old=b.final(b.a,b.base)
        self.base=b.scores(b.base,'validation')
    def grade(self,params,parent):
        import torch
        from surgery import collapse
        b=self.b
        if len(b.basis)>6:b.basis.clear()
        w=b.recipe(**params)
        new=b.final(b.a,w)
        health=collapse(self.old,new)
        health['max_l2']=float((new-self.old).norm(dim=1).max())
        if health['max_l2']>.003:health['flags'].append('language movement')
        norms={k:float(v.float().norm()/b.base[k].float().norm())for k,v in pieces(w).items()}
        if max(norms.values())>5:health['flags'].append('excessive weight norm')
        health['blocked']=bool(health['flags'])
        # Repeat with a different order and require agreement, not just equal totals.
        scores=b.scores(w,'validation')
        from surgery import report
        ix=torch.where(b.val)[0].flip(0)
        repeat=report(b.m[ix],b.signal(b.h[ix],w),b.dest[ix])
        for k in ('sight','hearing'):
            if scores[k]['pred']!=repeat[k]['pred'][::-1]:health['flags'].append('unstable '+k)
        for k in ('drawing','speech'):
            if abs(scores[k]['snr']-repeat[k]['snr'])>.1:health['flags'].append('unstable '+k)
        verdict=evaluate(parent,scores,health)
        if params['control']!='donor':
            verdict['accepted']=False;verdict['reasons'].append('control only')
        return dict(params=params,scores=scores,health=health,norms=norms,verdict=verdict),w

def pilot(root,out,*,steps,seconds,seed=72,cap=4096,patience=200,device='cuda'):
    from wide import setup,compact
    root=Path(root).resolve();out=Path(out).resolve();out.mkdir(exist_ok=True,parents=True)
    need(1<=steps<=9999999 and 0<seconds<=86400*30 and cap>=64 and patience>=1,'provide bounded limits')
    t=time.monotonic()
    with lock(out):
        plan=out/'plan.json'
        signature=dict(version=VERSION,seed=seed,files=fingerprint(root),device=device)
        if not plan.exists():immutable(plan,signature)
        need(read(plan)==signature,'changed data or recipe code; use a new run')
        rows=journal(out)
        best=next((r for r in rows[::-1]if r.get('checkpoint')),None)
        b=setup(root,device)
        teacher=Coach(b)
        old=teacher.base if best is None else best['scores']
        if best:
            restored=b.scores(load_graft(b,out/best['checkpoint']['file']),'validation')
            need(as_rows(restored)==as_rows(old),'cannot reproduce prior head')
        print('initial validation',compact(old),flush=True)
        prev=sha(out/f'step-{len(rows)-1:07}.json')if rows else None
        used=sum(p.stat().st_size for p in out.iterdir()if p.is_file())
        why='step limit'
        for i in range(len(rows),steps):
            if (out/'STOP').exists():why='STOP';break
            if time.monotonic()-t>=seconds:why='time budget';break
            if used+32*1024**2>cap*1024**2 or shutil.disk_usage(out).free<2*1024**3:why='disk budget';break
            if i-(best['step']if best else -1)>patience:why='no further gains';break
            p=recipe(i,seed,best['params']if best else None)
            rec,w=teacher.grade(p,old)
            rec.update(step=i,run=sha(plan),previous=prev,parent=best['step']if best else None)
            if rec['verdict']['accepted']:
                rec['checkpoint']=write_tensors(out/f'accepted-{i:07}.safetensors',pieces(w))
                used+= (out/rec['checkpoint']['file']).stat().st_size
                old=rec['scores'];best=rec
            fn=out/f'step-{i:07}.json'
            prev=immutable(fn,rec)
            used+=fn.stat().st_size
            if i<4 or i%10==0 or rec['verdict']['accepted']:print('step',i,compact(rec['scores']),rec['verdict']['reasons']or 'checkpoint',flush=True)
            del w
        print('stopped',why,'best',best and best['step'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root');p.add_argument('out')
    for k,n in [('steps',120),('seconds',600),('seed',72),('cap',4096),('patience',200)]:p.add_argument('--'+k,type=int,default=n)
    p.add_argument('--device',default='cuda',choices=['cpu','cuda'])
    pilot(**vars(p.parse_args()))
