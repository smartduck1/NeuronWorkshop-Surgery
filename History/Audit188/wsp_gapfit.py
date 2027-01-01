"""Train a tiny insertion-only tagger with independently replayable epochs.

All features at inference are characters from the same field. Numbers,
existing gaps, case, punctuation and order cannot be rewritten by this model.
"""
import argparse,math,time,json,copy
import numpy as np
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from safetensors.torch import save_file,load_file
from vision_inputs import digest,read,write,check,session
from wsp_gapcodec import readset,L,LAST,BASE
import wsp_gapcodec as codec

class Block(nn.Module):
    def __init__(self,n,d):
        super().__init__()
        self.seq=nn.Sequential(nn.Conv1d(n,n,3,padding=d,dilation=d,bias=False),
                               nn.BatchNorm1d(n),nn.GELU(),nn.Dropout(.09),
                               nn.Conv1d(n,n,3,padding=1,bias=False),nn.BatchNorm1d(n))
    def forward(self,x):
        return F.gelu(x+self.seq(x))

class Gap(nn.Module):
    def __init__(self,width=48):
        super().__init__();self.width=width
        k=torch.arange(LAST);syllable=(k-BASE).clamp_min(0)
        parts=torch.stack([k,(1+syllable//588)*(k>=BASE),(1+syllable//28%21)*(k>=BASE),
                           (1+syllable%28)*(k>=BASE)],1)
        self.register_buffer('parts',parts,persistent=False)
        self.features=nn.ModuleList([nn.Embedding(c,w,padding_idx=0)for c,w in zip((LAST,20,22,29),(12,8,6,6))])
        self.stem=nn.Sequential(nn.Dropout(.11),nn.Conv1d(32,width,3,padding=1,bias=False),
                                    nn.BatchNorm1d(width),nn.GELU())
        self.blocks=nn.ModuleList([Block(width,p)for p in [1,1,2,4,1]])
        self.head=nn.Conv1d(width,1,1)
    def table(self,x):
        return torch.cat([v(x[:,:,i])for i,v in enumerate(self.features)],-1)
    def forward(self,codes):
        z=self.table(F.embedding(codes,self.parts))
        x=self.stem(z.transpose(1,2))
        valid=(codes>0).to(x.dtype).unsqueeze(1)
        for layer in self.blocks:x=layer(x*valid)
        return self.head(x).squeeze(1)

def metric(logits,y,cut=0.):
    valid=y>=0
    t=(y==1);p=(logits>cut)&valid
    tp=int((t&p).sum());fp=int((~t&p).sum());fn=int((t&~p).sum())
    return dict(n=len(y),gaps=int(valid.sum()),tp=tp,fp=fp,fn=fn,precision=tp/max(1,tp+fp),
             recall=tp/max(1,tp+fn),f1=2*tp/max(1,2*tp+fp+fn),exact=int((p==t).all(1).sum()))

def stream(a):
    x,y=readset(a.bank,'train');print('train',len(y),'gaps',int((y>=0).sum()),flush=True)
    return torch.from_numpy(x).to(a.device),torch.from_numpy(y).to(a.device)

@torch.inference_mode()
def infer(net,v,device,batch=128):
    net.eval()
    return torch.cat([net(z.to(device)).cpu() for z in torch.from_numpy(v).split(batch)]).numpy()

def train(a):
    x,y=stream(a)
    val,labels=readset(a.bank,'dev')
    net=Gap(a.width)
    prev=None
    if a.parent:
        model,s=branch(a.parent)
        check(net.width==model.width,'width mismatch')
        net.load_state_dict(model.state_dict());prev=s['weights']
    net.to(a.device)
    layers=[net.features,net.stem,*net.blocks,net.head]
    frozen=layers[:a.freeze]
    check(not frozen or (a.parent and len(frozen)<len(layers)),'freeze only with a parent')
    for v in frozen:v.requires_grad_(False)
    trainable=[p for p in net.parameters()if p.requires_grad]
    opt=torch.optim.AdamW(trainable,lr=a.lr,weight_decay=.001)
    batches=math.ceil(len(x)/a.batch)
    rate=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=a.lr,epochs=a.epochs,steps_per_epoch=batches,pct_start=.12)
    scaler=torch.amp.GradScaler('cuda',enabled=a.amp)
    out=a.out;out.mkdir(exist_ok=False)
    write(out/'plan.json',dict(bank=digest(a.bank/'plan.json'),program=digest(__file__),codec=digest(codec.__file__),
          seed=a.seed,width=a.width,parent=prev,freeze=a.freeze,lr=a.lr,epochs=a.epochs,amp=a.amp,
          batch=a.batch,selection='dev gap F1, then exact sentences and earlier epoch',torch=str(torch.__version__),
          architecture='syllable and three jamo embeddings, five residual blocks, one binary head',
          parameters=sum(p.numel()for p in net.parameters()),trainable=sum(p.numel()for p in trainable)))
    card=digest(out/'plan.json');t=time.monotonic();allinfo=[]
    for epoch in range(1,a.epochs+1):
        net.train()
        for layer in frozen:layer.eval()
        for step,ids in enumerate(torch.randperm(len(x),device=a.device).split(a.batch)):
            cx=x.index_select(0,ids);cy=y.index_select(0,ids)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=a.device.type,dtype=torch.float16,enabled=a.amp):
                logits=net(cx)
            loss=F.binary_cross_entropy_with_logits(logits.float(),cy.clamp_min(0),reduction='none')
            mask=cy>=0
            loss=(loss*mask).sum()/mask.sum().clamp_min(1)
            scaler.scale(loss).backward();scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(trainable,1.25)
            scaler.step(opt);scaler.update();rate.step()
            if step%180==0:
                l=float(loss.detach());check(np.isfinite(l),'nonfinite loss')
                print(epoch,step,round(l,5),round(time.monotonic()-t,1),flush=True)
            if a.rest_ms:time.sleep(a.rest_ms/1000.)
        z=infer(net,val,a.device)
        check(np.isfinite(z).all(),'nonfinite dev predictions')
        m=metric(z,labels)
        name='e%03d'%epoch;w=out/(name+'.safetensors');tr=out/(name+'.npy')
        check(not w.exists(),'duplicate')
        save_file({k:v.detach().cpu().contiguous()for k,v in net.state_dict().items()},w)
        with tr.open('xb')as f:np.save(f,z,allow_pickle=False)
        info=dict(parent=prev,epoch=epoch,file=w.name,weights=digest(w),scores=digest(tr),plan=card,metrics=m)
        write(out/(name+'.json'),info)
        allinfo.append(info);prev=info['weights']
        print(epoch,'dev',round(m['f1'],5),m['exact'],'fp/fn',m['fp'],m['fn'],flush=True)
    choice=max(allinfo,key=lambda d:(d['metrics']['f1'],d['metrics']['exact']))
    write(out/'selection.json',choice)
    print('selected',choice['file'],choice['weights'])

def branch(out):
    selected=read(out/'selection.json')
    check(digest(out/'plan.json')==selected['plan'] and digest(out/selected['file'])==selected['weights'],'changed parent')
    net=Gap(read(out/'plan.json')['width'])
    net.load_state_dict(load_file(out/selected['file']))
    return net.eval(),selected

def seal(a):
    import onnx
    net,s=branch(a.out)
    path=a.out/'gap.onnx'
    check(not path.exists()and not(a.out/'sealed.json').exists(),'already exported')
    x,y=readset(a.bank,'dev')
    ex=torch.from_numpy(x[:2])
    with torch.no_grad():
        torch.onnx.export(net,ex,str(path),dynamo=False,opset_version=14,input_names=['codes'],
            output_names=['gap'],dynamic_axes={'codes':{0:'batch'},'gap':{0:'batch'}},do_constant_folding=True)
    onnx.checker.check_model(onnx.load(str(path)),full_check=True)
    q=session(path);native=infer(net,x,torch.device('cpu'))
    z=np.concatenate([q.run(None,{'codes':x[i:i+24]})[0]for i in range(0,len(x),24)])
    gap=float(np.abs(native-z).max());changed=int(((y>=0)&((native>0)!=(z>0))).sum())
    check(gap<.002 and not changed,'round trip changed decision')
    delays=[]
    for j in range(80):
        begin=time.monotonic()
        q.run(None,{'codes':x[j:j+1]})
        delays.append((time.monotonic()-begin)*1000)
    result=dict(weights=s['weights'],from_selection=digest(a.out/'selection.json'),graph=digest(path),
        codec=digest(codec.__file__),program=digest(__file__),bytes=path.stat().st_size,delta=gap,
        changes=changed,ms=float(np.median(delays)),dev=metric(z,y))
    write(a.out/'sealed.json',result)
    print(result)

def confirm(a):
    d=read(a.out/'sealed.json')
    check(digest(a.out/'selection.json')==d['from_selection']and digest(a.out/'gap.onnx')==d['graph']and
          digest(codec.__file__)==d['codec'],'drift')
    net=session(a.out/'gap.onnx')
    x,y=readset(a.bank,'test')
    z=np.concatenate([net.run(None,{'codes':x[i:i+32]})[0] for i in range(0,len(x),32)])
    path=a.out/'test.npy'
    with path.open('xb')as f:np.save(f,z,allow_pickle=False)
    result=dict(program=digest(__file__),sealed=digest(a.out/'sealed.json'),metrics=metric(z,y),scores=digest(path))
    write(a.out/'test.json',result)
    print(result['metrics'])

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('train','seal','confirm'))
    p.add_argument('bank',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--cuda',action='store_true');p.add_argument('--amp',action='store_true')
    p.add_argument('--width',type=int,default=48);p.add_argument('--epochs',type=int,default=12)
    p.add_argument('--batch',type=int,default=192);p.add_argument('--lr',type=float,default=.003)
    p.add_argument('--seed',type=int,default=670154);p.add_argument('--rest-ms',type=float,default=0.)
    p.add_argument('--parent',type=Path);p.add_argument('--freeze',type=int,default=0)
    a=p.parse_args();a.device=torch.device('cuda:0'if a.cuda else 'cpu')
    check(not a.amp or a.cuda,'mixed precision requires CUDA')
    torch.set_num_threads(2);torch.manual_seed(a.seed);np.random.seed(a.seed)
    if a.action!='train':
        check(read(a.out/'plan.json')['bank']==digest(a.bank/'plan.json'),'unbound evaluation')
    dict(train=train,seal=seal,confirm=confirm)[a.action](a)
