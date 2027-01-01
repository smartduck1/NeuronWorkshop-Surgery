"""Mobile text, contour and substrate estimator with immutable epoch witnesses.

Training sees only procedural counterfactuals. A separate challenge partition is
opened only by the confirm command, after checkpoint and graph hashes are fixed.
Log the per-example errors and the exact parent of every trial for later replay.
"""
from pathlib import Path
import os,time,json,collections,argparse,math,copy
from vision_inputs import check,digest,read,write,session,sha
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file,save_file

def conv(k,v,s=1):
    return nn.Sequential(nn.Conv2d(k,v,3,stride=s,padding=1,bias=False),nn.BatchNorm2d(v),nn.ReLU())

class Paper(nn.Module):
    def __init__(self,widths=(8,16,24,40)):
        super().__init__()
        a,b,c,d=widths
        self.widths=tuple(widths)
        self.fine=nn.Sequential(conv(3,a),conv(a,a))
        self.mid=nn.Sequential(conv(a,b,2),conv(b,b))
        self.wide=nn.Sequential(conv(b,c,2),conv(c,c))
        self.deep=nn.Sequential(conv(c,d,2),conv(d,d),conv(d,d))
        self.step3=nn.Sequential(conv(c+d,c),conv(c,c))
        self.step2=nn.Sequential(conv(b+c,b),conv(b,b))
        self.step1=nn.Sequential(conv(a+b,b),conv(b,b))
        self.read=nn.Conv2d(b,5,1)
    @staticmethod
    def join(x,y):
        return torch.cat((x,F.interpolate(y,scale_factor=2,mode='nearest')),1)
    def forward(self,x):
        a=self.fine(x)
        b=self.mid(a)
        c=self.wide(b)
        d=self.deep(c)
        c=self.step3(self.join(c,d))
        b=self.step2(self.join(b,c))
        return self.read(self.step1(self.join(a,b)))

def tensors(t):
    raw=t.permute(0,3,1,2).contiguous(memory_format=torch.channels_last).float().mul_(1/255.)
    return raw[:,:3],raw[:,3:6],raw[:,6:7],raw[:,7:8]

def dataset(bank,name):
    manifest=read(bank/'plan.json')
    group=manifest['splits'][name];data=bank/(name+'.npy');tags=bank/(name+'.json')
    check(digest(data)==group['array']and digest(tags)==group['tags'],'dataset changed')
    x=torch.from_numpy(np.load(data,allow_pickle=False))
    meta=read(tags)
    check(x.dtype==torch.uint8 and tuple(x.shape)==(len(meta),64,192,8)and len(meta)==group['n'],'input geometry')
    return x,meta

def loss(raw,o,target,a,f,extra=0.):
    cover=(a*5.).clamp(0.,1.)
    inside=(f*2.35).clamp(0.,1.)
    matte,ink,clean=o[:,:1],o[:,1:2],o[:,2:]
    p=matte.sigmoid()
    bce=F.binary_cross_entropy_with_logits(matte,cover)
    cbce=F.binary_cross_entropy_with_logits(ink,inside)
    weighted=1.+cover*4.
    gt=clean.sigmoid()
    surface=(weighted*(gt-target).abs()).mean()
    composed=raw+p*(gt-raw)
    blend=(composed-target).abs().mean()
    # Encourage the mask of the ink to stay inside that of the full paint.
    opacity=F.relu(ink.sigmoid()-p).mean()
    l=bce+.62*cbce+1.8*surface+3.5*blend+.5*opacity
    if extra:
        # Penalise obvious remnants without amplifying high-frequency errors
        # in the rest of the image. This knob is only used for a sibling trial.
        difference=(raw-target).abs().mean(1,keepdim=True).detach()
        l+=extra*((difference*F.softplus(-matte)*cover).mean()+.19*((1-cover)*F.softplus(matte)).mean())
    return l

@torch.no_grad()
def stats(raw,o,true,a,f):
    p=o.sigmoid();alpha=p[:,:1];face=p[:,1:2]
    ink=a>.44
    diff=(raw-true).abs().amax(1,keepdim=True)
    signal=ink&(diff>.14)
    blank=(a<.02)&(diff<.03)
    shown=(alpha>.45)
    repaired=raw+alpha*(p[:,2:]-raw)
    error=(repaired-true).abs().mean(1,keepdim=True)
    damage=(repaired-raw).abs().amax(1,keepdim=True)
    v=[signal,signal&~shown,blank,blank&shown,blank&(damage>.1),
       ink,ink&(error>.17),a>.10,(a>.1)&shown,shown,
       (face>.55)&(f>.28),face>.55,f>.28,
       error,diff,damage*blank,alpha*blank]
    return torch.stack([x.sum((1,2,3),dtype=torch.float32)for x in v],1)

KEYS='signal lost outside spill moved ink residual cover hit mask face_match face face_expected mae rawmax off_change off_prob'.split()
def summary(data):
    n=len(data)*192*64
    values=dict(zip(KEYS,data.astype(np.float64).sum(0).tolist()))
    ratio=lambda a,b:values[a]/max(values[b],1)
    miss=ratio('lost','signal')
    drift=ratio('moved','outside')
    residual=ratio('residual','ink')
    recall=ratio('hit','cover')
    prec=ratio('hit','mask')
    avg=values['mae']/n
    return dict(n=len(data),missing=miss,spill=ratio('spill','outside'),damage=drift,residual=residual,
        recall=recall,precision=prec,mae=avg*255,off_mae=ratio('off_change','outside')*255,
        objective=3*avg+miss+residual*.38+3*drift+.16*(1-prec),counts=values)
def batches(x,batch,shuffle):
    order=torch.randperm(len(x))if shuffle else torch.arange(len(x))
    for ix in order.split(batch):
        yield x[ix]
def normalize(raw):return (raw*2-1).contiguous(memory_format=torch.channels_last)

@torch.no_grad()
def evaluate(model,x,d,batch):
    model.eval();rows=[]
    for v in batches(x,batch,False):
        raw,ref,a,f=tensors(v.to(d))
        o=model(normalize(raw)).float()
        rows.append(stats(raw,o,ref,a,f).cpu())
    return torch.cat(rows).numpy()

def branch(out):
    s=read(out/'selection.json')
    check(s['plan']==digest(out/'plan.json')and s['weight']==digest(out/s['file']),'parent changed')
    model=Paper(read(out/'plan.json')['widths'])
    model.load_state_dict(load_file(out/s['file']))
    return model,s

def save(out,net,rows,tag,parent,plan,details):
    p=out/(tag+'.safetensors');m=out/(tag+'.npy')
    check(not p.exists()and not m.exists(),'checkpoint exists')
    save_file({k:v.detach().cpu().contiguous()for k,v in net.state_dict().items()},p)
    with m.open('xb')as f:np.save(f,rows,allow_pickle=False)
    info=dict(**details,parent=parent,file=p.name,weight=digest(p),rows=digest(m),plan=plan,metrics=summary(rows))
    write(out/(tag+'.json'),info)
    return info

def freeze(out,items):
    choice=min(items,key=lambda r:r['metrics']['objective'])
    write(out/'selection.json',choice)
    print('choice',choice['file'],choice['weight'],flush=True)

def describe(tag,m):
    print(tag,'lost %.3f%% damage %.3f%% residue %.3f%% MAE %.2f P/R %.1f %.1f'%(
        100*m['missing'],100*m['damage'],100*m['residual'],m['mae'],100*m['precision'],100*m['recall']),flush=True)

def train(a,d):
    x,_=dataset(a.bank,'train');z,_=dataset(a.bank,'select')
    parent=None
    if a.parent:
        net,chosen=branch(a.parent);parent=chosen['weight']
    else:net=Paper(tuple(map(int,a.widths.split(','))))
    net.to(d,memory_format=torch.channels_last)
    frozen=a.freeze
    check(frozen in range(8)and(frozen==0 or parent),'bad frozen depth')
    layers=list(net.children())
    for v in layers[:frozen]:v.requires_grad_(False)
    plan=dict(data=digest(a.bank/'plan.json'),widths=net.widths,parent=parent,seed=a.seed,epochs=a.epochs,
        freeze=frozen,alpha=a.alpha,lr=a.lr,batch=a.batch,amp=a.amp,fields=KEYS,script=digest(__file__),
        selection='minimum 3x MAE + loss fraction + 0.38x residual + 3x damage + 0.16x false paint fraction',
        device=torch.cuda.get_device_name(0)if a.cuda else'cpu',torch=str(torch.__version__))
    a.out.mkdir(exist_ok=False)
    write(a.out/'plan.json',plan)
    identity=digest(a.out/'plan.json')
    params=[v for v in net.parameters()if v.requires_grad]
    opt=torch.optim.AdamW(params,lr=a.lr,weight_decay=.002)
    rate=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=a.lr,epochs=a.epochs,steps_per_epoch=math.ceil(len(x)/a.batch),
                                             pct_start=.12)
    start=time.monotonic()
    scaler=torch.amp.GradScaler('cuda',enabled=a.amp)
    items=[];prev=parent
    print('samples',len(x),'per-epoch steps',math.ceil(len(x)/a.batch),'weights',sum(v.numel()for v in params),flush=True)
    for epoch in range(1,a.epochs+1):
        net.train()
        for layer in layers[:frozen]:layer.eval()
        for step,v in enumerate(batches(x,a.batch,True)):
            opt.zero_grad(set_to_none=True)
            raw,ref,matte,face=tensors(v.to(d))
            with torch.autocast(device_type=d.type,dtype=torch.float16,enabled=a.amp):
                o=net(normalize(raw))
            l=loss(raw,o.float(),ref,matte,face,a.alpha)
            scaler.scale(l).backward()
            scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(params,1.25)
            scaler.step(opt);scaler.update();rate.step()
            if step%180==0:
                y=float(l.detach())
                check(math.isfinite(y),'nonfinite')
                print(epoch,step,round(y,4),round(time.monotonic()-start,2),flush=True)
            if a.rest_ms>0:time.sleep(a.rest_ms/1000.)
        rows=evaluate(net,z,d,a.batch)
        info=save(a.out,net,rows,'e%03d'%epoch,prev,identity,
                  dict(epoch=epoch,seconds=round(time.monotonic()-start,3)))
        prev=info['weight'];items.append(info)
        describe('epoch%d'%epoch,info['metrics'])
    freeze(a.out,items)

def seal(a,d):
    import onnx
    m,s=branch(a.out)
    m=m.cpu().eval()
    check(digest(a.bank/'plan.json')==read(a.out/'plan.json')['data'],'unbound input')
    path=a.out/'paint.onnx'
    check(not path.exists()and not(a.out/'sealed.json').exists(),'already exported')
    ex=normalize(tensors(dataset(a.bank,'select')[0][:5])[0])
    model=nn.Sequential(m,nn.Sigmoid()).eval()
    with torch.no_grad():
        torch.onnx.export(model,ex[:1],str(path),dynamo=False,opset_version=14,input_names=['printed'],
             output_names=['layers'],dynamic_axes={'printed':{0:'N'},'layers':{0:'N'}},do_constant_folding=True)
        z=model(ex).numpy()
    onnx.checker.check_model(onnx.load(str(path)),full_check=True)
    q=session(path)
    predicted=q.run(None,{'printed':ex.numpy()})[0]
    eps=float(np.abs(z-predicted).max())
    check(eps<.0006,'export drift')
    deltas=[]
    for _ in range(18):
        t=time.monotonic();q.run(None,{'printed':ex.numpy()});deltas.append((time.monotonic()-t)*1000/len(ex))
    result=dict(weight=s['weight'],net=digest(path),raw=digest(a.out/'selection.json'),delta=eps,size=path.stat().st_size,
        ms_per_tile=float(np.median(deltas)),program=digest(__file__))
    write(a.out/'sealed.json',result)
    print(result)

def confirm(a,d):
    m,s=branch(a.out)
    card=read(a.out/'sealed.json')
    check(card['raw']==digest(a.out/'selection.json')and card['net']==digest(a.out/'paint.onnx'),'graph drift')
    check(digest(a.bank/'plan.json')==read(a.out/'plan.json')['data'],'unbound challenge')
    x,meta=dataset(a.bank,'challenge')
    rows=evaluate(m.to(d,memory_format=torch.channels_last),x,d,a.batch)
    result=dict(program=digest(__file__),sealed=digest(a.out/'sealed.json'),metrics=summary(rows),groups={})
    for key in ['kind','language','stack','background']:
        result['groups'][key]={str(v):summary(rows[np.array([u[key]==v for u in meta])])for v in set(u[key]for u in meta)}
    with (a.out/'challenge.npy').open('xb')as f:np.save(f,rows,allow_pickle=False)
    result['rows']=digest(a.out/'challenge.npy')
    write(a.out/'challenge.json',result)
    describe('challenge',result['metrics'])
    for k,v in sorted(result['groups']['kind'].items()):describe(k,v)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['train','seal','confirm'])
    p.add_argument('bank',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--parent',type=Path);p.add_argument('--freeze',type=int,default=0)
    p.add_argument('--widths',default='8,16,24,40')
    p.add_argument('--epochs',type=int,default=12);p.add_argument('--batch',type=int,default=24)
    p.add_argument('--alpha',type=float,default=0.);p.add_argument('--lr',type=float,default=.0024)
    p.add_argument('--seed',type=int,default=360154)
    p.add_argument('--rest-ms',type=float,default=0.);p.add_argument('--amp',action='store_true')
    p.add_argument('--cuda',action='store_true')
    a=p.parse_args()
    torch.set_num_threads(2);torch.manual_seed(a.seed);np.random.seed(a.seed)
    dev=torch.device('cuda:0'if a.cuda else'cpu')
    check(not a.amp or a.cuda,'mixed precision requires CUDA')
    dict(train=train,seal=seal,confirm=confirm)[a.mode](a,dev)
