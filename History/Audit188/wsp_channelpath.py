"""Optimise bounded channel fractions between two weight checkpoints.

Interpolate each output filter and bias *after* folding evaluation-mode
normalization. Optimise only those scalars, then reconstruct the original
network layout. No recalibration or label choices at runtime. Deterministic
replay checks both endpoints, projected weights, scores and every fraction.
"""
import argparse, copy, time, math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from vision_inputs import digest, read, write, check
import wsp_paperfit as fit
from safetensors.torch import save_file, load_file

def pair(net):
    names = dict(net.named_modules())
    items = {}
    for k,v in names.items():
        if not isinstance(v,nn.Conv2d): continue
        bn = None
        if k.endswith('.0'):
            bn = names[k[:-1]+'1']
            check(isinstance(bn,nn.BatchNorm2d) and bn.num_features==v.out_channels and v.bias is None,'unexpected normalizer')
        else:
            check(v.bias is not None and k=='read','unknown convolution')
        check(v.padding_mode=='zeros','unexpected padding mode')
        items[k]=(v,bn)
    return items

def folded(c,n):
    w=c.weight.detach().double()
    if n is None:return w,c.bias.detach().double()
    gain=n.weight.detach().double() / (n.running_var.detach().double()+n.eps).sqrt()
    return w*gain[:,None,None,None], n.bias.detach().double()-n.running_mean.detach().double()*gain

def put_conv(net,path,op):
    parent,key=path.rsplit('.',1) if '.' in path else ('',path)
    setattr(net.get_submodule(parent),key,op)

class Mix(nn.Module):
    def __init__(self,left,right,initial):
        super().__init__()
        c,n=left
        a,b=folded(c,n)
        p,q=folded(*right)
        self.stride=c.stride
        self.padding=c.padding
        self.dilation=c.dilation
        self.groups=c.groups
        active=(a!=p).flatten(1).any(1)|(b!=q)
        for name,t in [('base',a),('offset',b),('step',p-a),('bias',q-b),('active',active)]:
            self.register_buffer(name,t.float())
        self.alpha=nn.Parameter(torch.full_like(self.offset,float(initial))*self.active,
                                requires_grad=bool(active.any()))

    def forward(self,x):
        coeff=self.alpha*self.active
        w=self.base+coeff[:,None,None,None]*self.step
        b=self.offset+coeff*self.bias
        return F.conv2d(x,w,b,self.stride,self.padding,self.dilation,self.groups)

def construct(left,right,initial):
    check(left.widths==right.widths and not left.training and not right.training,'use matching eval models')
    template=copy.deepcopy(left).requires_grad_(False)
    low=pair(left);high=pair(right)
    check(low.keys()==high.keys(),'architecture mismatch')
    for k in low:
        op=Mix(low[k],high[k],initial)
        put_conv(template,k,op)
        if low[k][1] is not None:put_conv(template,k[:-1]+'1',nn.Identity())
    return template.eval()

def layers(net):return {k:v for k,v in net.named_modules()if isinstance(v,Mix)}

def gates(net):
    return {k:(v.alpha*v.active).detach().cpu().clone()for k,v in layers(net).items()}

@torch.no_grad()
def reconstruct(left,right,fractions):
    # Condition on the parent scale. At a zero (or extremely small) gain,
    # use an equivalent unit gain basis rather than dividing by that value.
    net=copy.deepcopy(left)
    low,high=pair(left),pair(right)
    check(sorted(fractions)==sorted(low)==sorted(high),'gate set changed')
    for k,(c,n) in pair(net).items():
        g=fractions[k].double().cpu()
        check(g.shape==(c.out_channels,)and torch.isfinite(g).all().item() and bool((g>=0).all()and(g<=1).all()),'invalid channel fraction')
        a,b=folded(*low[k]);p,q=folded(*high[k])
        w=a+(p-a)*g[:,None,None,None]
        z=b+(q-b)*g
        if n is None:
            c.weight.copy_(w);c.bias.copy_(z)
        else:
            std=(n.running_var.double()+n.eps).sqrt()
            gamma=n.weight.double()
            rare=((gamma/std).abs()<.001)&(g>0.)
            gamma[rare]=std[rare]
            n.weight.copy_(gamma)
            gain=n.weight.double()/std
            changed=g!=0
            c.weight[changed]=(w[changed]/gain[changed,None,None,None]).to(c.weight)
            n.bias[changed]=(z[changed]+gain[changed]*n.running_mean[changed].double()).to(n.bias)
            # Preserve exact bytes at an endpoint (batch counter is unused).
            for target,source in [(c,high[k][0]),(n,high[k][1])]:
                for name,x in target.state_dict().items():
                    if x.ndim>0:x[g==1]=source.state_dict()[name][g==1]
        u,v=folded(c,n)
        check(torch.allclose(u,w,rtol=2e-5,atol=1e-6)and torch.allclose(v,z,rtol=2e-5,atol=1e-6),'fold reconstruction mismatch')
    return net.eval()

@torch.no_grad()
def probe(mix,left,right,samples,device):
    z=fit.normalize(fit.tensors(samples.to(device))[0])
    before=gates(mix);errors=[]
    for value,ref in [(0,left),(1,right),(None,reconstruct(left,right,before))]:
        for k,layer in layers(mix).items():
            layer.alpha.copy_(before[k].to(device) if value is None else layer.active*value)
        target=copy.deepcopy(ref).to(device,memory_format=torch.channels_last)
        m=mix(z);y=target(z)
        e=float((m.sigmoid()-y.sigmoid()).abs().max())
        check(torch.isfinite(m).all().item()and e<.0002,'fold drift '+str(e))
        errors.append(e)
    return errors

def cost(raw,labels,o,mask,face,protect):
    # Smooth losses anchored to independent paired targets, plus a local
    # penalty on high-contrast missed strokes and painting empty space.
    main=fit.loss(raw,o,labels,mask,face)
    diff=(raw-labels).abs().amax(1,keepdim=True)
    signal=(mask>.44)&(diff>.14)
    off=(mask<.02)&(diff<.03)
    prob=o.sigmoid()
    repaired=raw+prob[:,:1]*(prob[:,2:]-raw)
    bad=(repaired-raw).abs().amax(1,keepdim=True)
    residual=(repaired-labels).abs().mean(1,keepdim=True)
    def mean(error,region):
        return (error*region).sum()/region.sum().clamp(min=1)
    lost=mean(F.softplus(-o[:,:1]-.20),signal)
    outside=mean(F.softplus((bad-.095)*35.)/35.,off)
    residue=mean(F.softplus((residual-.135)*20.)/20.,mask>.44)
    return main+protect*lost+2.8*outside+1.4*residue

def parents(a):
    left,base=fit.branch(a.base)
    right,end=fit.branch(a.child)
    check(read(a.child/'plan.json')['parent']==base['weight'],'checkpoints are not consecutive')
    return left.eval(),right.eval(),base['weight'],end['weight']
def run(a):
    check(0<=a.initial<=1 and 1<=a.epochs<=200 and 4<=a.batch<=256 and
          0<a.lr<1 and 0<=a.protect<=2 and 0<=a.pause<=1,'invalid search')
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    device=torch.device('cuda:0' if a.cuda else 'cpu')
    left,right,base,child=parents(a)
    mix=construct(left,right,a.initial).to(device,memory_format=torch.channels_last)
    sel,_=fit.dataset(a.bank,'select')
    smoke=probe(mix,left,right,sel[:10],device)
    print('endpoint and interior deviations',smoke,flush=True)
    count=sum(int(v.active.sum())for v in layers(mix).values())
    check(count>0,'no changed filters')
    if a.replay:
        plan=read(a.out/'plan.json')
        check(plan['script']==digest(fit.__file__) and plan['interpolator']==digest(__file__) and
              plan['parent']==base and plan['destination']==child and plan['data']==digest(a.bank/'plan.json'),'changed inputs')
        prev=base
        for step in range(1,plan['epochs']+1):
            name='e%03d'%step
            info=read(a.out/(name+'.json'))
            path=a.out/(name+'.gates.safetensors')
            weights=a.out/(name+'.safetensors')
            check(info['plan']==digest(a.out/'plan.json') and info['parent']==prev and
                  info['gates']==digest(path) and info['weight']==digest(weights) and
                  info['rows']==digest(a.out/(name+'.npy')),'changed result')
            net=reconstruct(left,right,load_file(path))
            target=load_file(weights)
            check(set(net.state_dict())==set(target)and all(torch.equal(x,target[k])for k,x in net.state_dict().items()),'reconstruction failed')
            prev=info['weight']
        choice=read(a.out/'selection.json')
        check(choice==read(a.out/('e%03d.json'%choice['epoch'])) and choice['epoch'] in range(1,plan['epochs']+1),'unknown epoch')
        print('exact reconstruction',plan['epochs'],'checkpoints')
        return
    samples,_=fit.dataset(a.bank,'train')
    manifest=dict(data=digest(a.bank/'plan.json'),widths=left.widths,parent=base,destination=child,
             script=digest(fit.__file__),interpolator=digest(__file__),fields=fit.KEYS,epochs=a.epochs,
             batch=a.batch,initial=a.initial,lr=a.lr,seed=a.seed,protect=a.protect,fold_checks=smoke,
             trainable=count,total=sum(p.numel()for p in left.parameters()),selection='select objective plus extra occupancy loss',
             torch=str(torch.__version__),device=torch.cuda.get_device_name(0)if a.cuda else 'cpu')
    a.out.mkdir(exist_ok=False)
    write(a.out/'plan.json',manifest)
    plan=digest(a.out/'plan.json')
    params=[x for x in mix.parameters()if x.requires_grad]
    print('learned fractions',count,'parameters',manifest['total'],flush=True)
    optimizer=torch.optim.Adam(params,lr=a.lr)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,a.epochs*math.ceil(len(samples)/a.batch),eta_min=a.lr*.04)
    items=[]
    prev=base
    for step in range(1,a.epochs+1):
        mix.eval()
        for n,value in enumerate(fit.batches(samples,a.batch,True)):
            raw,ref,alpha,face=fit.tensors(value.to(device))
            optimizer.zero_grad(set_to_none=True)
            prediction=mix(fit.normalize(raw))
            loss=cost(raw,ref,prediction,alpha,face,a.protect)
            loss.backward()
            nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            with torch.no_grad():
                for v in params:v.clamp_(0.,1.)
            if a.pause:time.sleep(a.pause)
            if n%225==0:print(step,n,round(float(loss.detach()),5),flush=True)
        name='e%03d'%step
        state=gates(mix)
        proof=probe(mix,left,right,sel[:10],device)
        temp=reconstruct(left,right,state)
        traces=fit.evaluate(temp.to(device,memory_format=torch.channels_last),sel,device,a.batch)
        check(np.isfinite(traces).all(),'unbounded output')
        path=a.out/(name+'.gates.safetensors')
        save_file(state,path)
        summary={}
        for k,vec in state.items():
            changed=vec[layers(mix)[k].active.cpu()>0]
            if len(changed):
                summary[k]=dict(channels=len(changed),off=int((changed==0.).sum()),on=int((changed==1.).sum()),
                                mean=float(changed.mean()),spread=float(changed.std(unbiased=False)))
        metrics=fit.summary(traces)
        selection=metrics['objective']+.60*metrics['missing']
        item=fit.save(a.out,temp,traces,name,prev,plan,dict(epoch=step,gates=digest(path),summary=summary,
                                                          selection=selection,fold_checks=proof))
        prev=item['weight']
        items.append(item)
        fit.describe(name,metrics)
    choice=min(items,key=lambda x:x['selection'])
    write(a.out/'selection.json',choice)
    print('selected',choice['file'],choice['weight'])

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['bank','base','child','out']:p.add_argument(k,type=Path)
    p.add_argument('--batch',type=int,default=40);p.add_argument('--epochs',type=int,default=5)
    p.add_argument('--lr',type=float,default=.030);p.add_argument('--initial',type=float,default=.60)
    p.add_argument('--protect',type=float,default=.21);p.add_argument('--pause',type=float,default=.008)
    p.add_argument('--seed',type=int,default=781823)
    p.add_argument('--cuda',action='store_true');p.add_argument('--replay',action='store_true')
    run(p.parse_args())
