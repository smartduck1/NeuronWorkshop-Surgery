"""Model Frankenstining. Transport a donor operator into existing neurons using paired activations and protected language inputs."""
import torch
import torch.nn.functional as F
import math

def need(test,msg):
    if not test:raise ValueError(msg)
def unit(a):return F.normalize(a.float(),dim=-1)
def sphere(a):
    x=a.float()
    return (x*torch.rsqrt(x.square().sum(-1,keepdim=True)+1.e-6)).half()
def writable(x,protected):
    if protected is None or len(protected)==0:return x
    need(x.ndim==protected.ndim==2 and x.shape[1]==protected.shape[1],"different coordinates")
    # Rank-revealing solve on the smaller covariance, remove duplicated anchors.
    evals,v=torch.linalg.eigh(protected@protected.T)
    keep=evals>max(1e-6,float(evals.max())*1.e-6)
    q=protected.T@(v[:,keep]/evals[keep].sqrt())
    return x-(x@q)@q.T
def inverse(x,protected,ridge):
    need(ridge>0 and math.isfinite(ridge) and len(x)>0 and x.ndim==2 and torch.isfinite(x).all(),"bad inverse inputs")
    z=writable(x,protected)
    need(z.norm()>1e-5*x.norm(),"no available direction")
    k=z@z.T
    k.diagonal().add_(ridge)
    return torch.cholesky_solve(z,torch.linalg.cholesky(k))

def transplant(donor,source,host,protected,*,ridge=.01,scale=1.,limit=50.0):
    """Return a matrix with shape [donor outputs, recipient inputs]. Rows are paired by sample, never by neuron index."""
    need(host.ndim==source.ndim==donor.ndim==2 and len(host)==len(source) and donor.shape[1]==source.shape[1],'unmatched donor and recipient')
    need(all(torch.isfinite(a).all() for a in [host,source,donor]),'non-finite donor')
    target=source@donor.T
    result=scale*(target.T@inverse(host,protected,ridge))
    need(torch.isfinite(result).all()and result.abs().max()<=limit,'unsafe transfer')
    return result

def density_rank(x):
    a=x.float()-x.float().mean(0)
    k=(a@a.T) if a.shape[0]<a.shape[1] else a.T@a
    return float(k.trace().square()/k.square().sum().clamp_min(1e-18))
def collapse(ref,out,*,min_ratio=.45,gain_max=3.,similar=.9999):
    """Independent guard for degenerate states, exploding norms, and near-constant outputs."""
    need(out.shape==ref.shape and out.ndim==2 and len(out)>1,'collapse panel')
    if not torch.isfinite(ref).all() or not torch.isfinite(out).all():return {'blocked':True,'flags':['non-finite']}
    gain=float((out.norm(dim=1)/ref.norm(dim=1).clamp_min(1e-8)).max())
    r0,r=density_rank(ref),density_rank(out)
    chord=float(unit(out).mean(0).norm())
    flags=[]
    if r<max(.1,r0*min_ratio):flags.append('rank')
    if gain>gain_max:flags.append('gain')
    if chord>similar:flags.append('constant')
    if (out.norm(dim=1)<1e-8).any():flags.append('silent')
    return dict(blocked=bool(flags),flags=flags,rank=r,parent_rank=r0,max_gain=gain,mean_direction=chord)
def cycle(step,x,limit=5,eps=1e-5,cap=3.):
    """Bounded iterative feedback. A repeated state never drives an infinite loop."""
    need(1<=limit<=64 and torch.isfinite(x).all(),'invalid start')
    states=[x.clone()]
    reason='budget'
    for _ in range(limit):
        nxt=step(states[-1].clone())
        if nxt.shape!=x.shape or not torch.isfinite(nxt).all() or nxt.norm()>cap*max(float(x.norm()),1.):reason='unsafe';break
        matches=[i for i,s in enumerate(states) if (s-nxt).norm()<=eps*max(float(s.norm()),1.)]
        if matches:
            reason='fixed point' if matches[-1]==len(states)-1 else 'cycle'
            break
        states.append(nxt.clone())
    return states,reason

def teacher_features(m,x,data,control,seed):
    # Contract each copied donor operator in its own basis before solving the recipient map.
    dev=x.device
    g=torch.Generator(device=dev).manual_seed(seed)
    def layer(name):
        a=torch.as_tensor(data[name],device=dev)
        if control=='random':
            a=torch.randn(a.shape,device=dev,generator=g)
        if control=='shuffled':
            a=a.flatten()[torch.randperm(a.numel(),generator=g,device=dev)].reshape(a.shape)
        return unit(a.flatten(1)).view_as(a)
    # All four banks produce 256 projections. BF16 storage is applied after composition.
    a=x[m==0,:256].view(-1,1,16,16)
    y=F.conv2d(a,layer('ocr')[:16,None],padding=1)
    glyph=F.avg_pool2d(F.silu(y*10),4).flatten(1)
    a=x[m==1,:2254].view(-1,14,161)
    ear=(a@layer('ear').T).transpose(1,2)
    voice=F.adaptive_avg_pool1d(ear[:,:64],4).flatten(1)
    a=x[m==2,:2304].view(-1,144,4,4)
    image=F.conv2d(F.interpolate(a,scale_factor=2),layer('vae'),padding=1).flatten(1)
    wave=x[m==3,:512]@layer('voc')[:256].T
    return [glyph,voice,image,wave]

def rounded(x):return x.to(torch.bfloat16).half()
class Workshop:
    """A cached FFN bench. All candidates go through BF16 serialization rounding before testing."""
    def __init__(self,d,data,dev='cuda'):
        self.d=d;self.data=data
        m,s,y,k=torch.as_tensor(data['spec'],device=dev).T
        self.m,self.s,self.y,self.k=m,s,y,k
        self.train=s==0
        self.val=s==1
        self.test=s==2
        self.x=d['x'].float()
        self.h=d['media']
        self.dest=torch.zeros((len(s),1034),device=dev)
        self.dest[m<2,:10]=F.one_hot(y[m<2],10).float()*.55
        raw=torch.as_tensor(data['data'],device=dev)
        self.dest[m>=2,10:]=raw[m>=2,:1024]*.28
        self.base={k:d[k] for k in ['up_proj.weight','gate_proj.weight','down_proj.weight']}
        self.a=d['anchors'];self.t=d['text']
        self.sg=d['suv_gate']*math.sqrt(2560); self.su=d['suv_up']*math.sqrt(2560)
        self.rate=(d['alpha'].abs().half())
        self.z0=self.act(self.a,self.base)
        score=self.z0.float().square().mean(0).sqrt()+self.z0.float().abs().amax(0)*.1
        score[(self.sg.abs()<12)|(self.su.abs()<12)]=torch.inf
        self.idx=torch.argsort(score)[:1024]
        need(torch.isfinite(score[self.idx]).all(),'too few healthy rows')
        self.dual=inverse(self.h[self.train],self.a,.004)
        self.basis={}
    def act(self,h,w):
        h=h.half()
        g=(h@w['gate_proj.weight'].T)*self.sg
        u=(h@w['up_proj.weight'].T)*self.su
        return sphere(F.silu(g)*u)
    def signal(self,h,w):
        return (self.act(h,w)@w['down_proj.weight'].T).float()
    def final(self,h,w):
        x=h.half()
        return sphere(x+self.rate*(sphere(self.signal(x,w))-x)).float()
    def moves(self,control='donor',seed=72):
        key=control,seed
        if key in self.basis:return self.basis[key]
        ix=self.train
        mode=self.m[ix]
        banks=teacher_features(mode,self.x[ix],self.data,control,seed)
        keys=torch.zeros((len(mode),1024),device=mode.device)
        gates=torch.zeros_like(keys)
        for j,z in enumerate(banks):
            sel=mode==j
            span=slice(j*256,(j+1)*256)
            keys[sel,span]=unit(z-z.mean(0))*16
            gates[sel,span]=1
        moves={}
        for field,val,gain in [('gate_proj.weight',gates,self.sg),('up_proj.weight',keys,self.su)]:
            moves[field]=(val.T@self.dual)/gain[self.idx,None].float()
        self.basis[key]=moves
        return moves
    def graft(self,amp,control='donor',seed=72):
        w=dict(self.base)
        if amp:
            for name,move in self.moves(control,seed).items():
                p=w[name].clone()
                p[self.idx]=rounded(p[self.idx].float()+move*amp)
                w[name]=p
        return w
    def fit(self,amp,ridge,control='donor',seed=72,mix=1.):
        w=self.graft(amp,control,seed)
        z=self.act(self.h[self.train],w)
        keep=self.act(self.a,w)
        # The first 10 physical output coordinates carry digit scores, the next 1024 carry pixels or PCM.
        dual=inverse(z.float(),keep.float(),ridge)
        base=self.base['down_proj.weight']
        res=self.dest[self.train]-(z@base[:1034].T).float()
        change=res.T@dual
        p=base.clone()
        p[:1034]=rounded(base[:1034].float()+mix*change)
        w['down_proj.weight']=p
        return w
    def scores(self,w,subset):
        ix={'fit':self.train,'validation':self.val,'reserve':self.test}[subset]
        y=self.signal(self.h[ix],w)
        return report(self.m[ix],y,self.dest[ix])
def report(m,y,truth):
    results={}
    for tag,name in enumerate(['sight','hearing','drawing','speech']):
        ix=m==tag
        t,a=truth[ix],y[ix]
        if not torch.isfinite(a).all():raise ValueError('nonfinite signal')
        if tag<2:
            pred=a[:,:10].argmax(1)
            ok=pred==t[:,:10].argmax(1)
            results[name]={'correct':int(ok.sum()),'n':len(t),'accuracy':float(ok.float().mean()),'coverage':len(torch.unique(pred)),'pred':pred.tolist(),'ok':ok.tolist()}
        else:
            n=256 if tag==2 else 1024
            x=a[:,10:10+n]/.28;ref=t[:,10:10+n]/.28
            mse=(x-ref).square().mean()
            results[name]={'mse':float(mse),'snr':float(10*torch.log10(ref.square().mean()/mse.clamp_min(1e-12))),'cosine':float(F.cosine_similarity(x.flatten(),ref.flatten(),dim=0)),'rank':density_rank(x),'peak':float(x.abs().max())}
    return results
def compact(r):
    return [r['sight']['correct'],r['hearing']['correct'],*[round(r[k]['snr'],2)for k in ['drawing','speech']]]
