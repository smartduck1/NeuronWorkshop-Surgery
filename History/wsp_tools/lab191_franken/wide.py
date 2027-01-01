"""Native-width extension of the existing Dory FFN. No additional submodule, separate head or runtime model."""
from surgery import *
import numpy as np
from safetensors.torch import load_file

def setup(root='.',device='cuda',depth='depth2.safetensors',block=0):
    from pathlib import Path
    root=Path(root)
    d=load_file(root/'cache.safetensors',device=device)
    if depth:
        f=load_file(root/depth,device=device)
        d.update(media=f[str(block)],x=f['x'])
    d.update(load_file(root/'calibration.safetensors',device=device))
    if block==0:d.update(load_file(root/'early.safetensors',device=device))
    return Wide(d,np.load(root/'bank.npz'),device)

def gate_plane(h,labels,neg):
    # Five-way margin classifier. Text calibration is separate from the protected prompts and corpus.
    a=torch.cat([h,neg])
    targets=torch.full((len(a),4),-2.,device=a.device)
    targets[:len(h)]=F.one_hot(labels,4).float()*2.-1.
    gram=a.T@a
    gram.diagonal().add_(.05)
    return torch.cholesky_solve(a.T@targets,torch.linalg.cholesky(gram)).T

class Wide(Workshop):
    def __init__(self,d,data,dev):
        super().__init__(d,data,dev)
        self.bank=256
        ix=self.train
        h=self.h[ix]
        mode=self.m[ix]
        self.plane=gate_plane(h,mode,torch.cat([self.a,d['negative']]))
        self.align=inverse(h,None,.009)
        self.base.update(suv_up=d['suv_up'],suv_gate=d['suv_gate'])
        self.sg=self.su=None
        self.ref=self.final(self.t,self.base)
    def act(self,h,w):
        if 'suv_gate' not in w:return super().act(h,w)
        h=h.half()
        g=(h@w['gate_proj.weight'].T)*(w['suv_gate']*math.sqrt(2560))
        u=(h@w['up_proj.weight'].T)*(w['suv_up']*math.sqrt(2560))
        return sphere(F.silu(g)*u)
    def moves(self,control,seed):
        key=(control,seed)
        if key in self.basis:return self.basis[key]
        mode=self.m[self.train]
        # Store transformed donor rows. An explicit constant column is learned per bank.
        kernels=teacher_features(mode,self.x[self.train],self.data,control,seed)
        rows=[]
        for j,values in enumerate(kernels):
            sel=mode==j
            centered=values-values.mean(0,keepdims=True)
            teacher=unit(centered)*16.
            teacher[:,0]=6. if j>=2 else 1.
            rows.append(teacher.T@self.align[sel])
        up=torch.cat(rows)
        self.basis[key]=up
        return up
    def graft(self,amp,control='donor',seed=72,sharp=14.,width=256,interaction=.65):
        need(0<amp<=128 and 1<width<=256 and sharp<=96,'edit size')
        w=dict(self.base)
        if control=='identity':
            up=self.x[self.train].reshape(-1,4,640)[:,:,:256].reshape(-1,1024)
            up=unit(up)*32
            up=up.T@self.align
        else:up=self.moves(control,seed)
        up=up.reshape(4,256,-1)[:,:width].reshape(-1,2560)
        gate=self.plane.repeat_interleave(width,dim=0)
        # Different projections on the two sides of SwiGLU create digit-by-frame interactions.
        # Keep this component small on the language calibration set.
        if interaction:
            p=up[2*width:].view(2,width,-1).roll(width//3,dims=1).flatten(0,1)
            t=self.d['negative']
            risk=(t@p.T).abs().amax(0).clamp_min(.65)
            gate[2*width:]+=interaction*p/risk[:,None]
        for key,new in [('up',up*amp),('gate',gate*sharp)]:
            name=key+'_proj.weight'
            w[name]=torch.cat([w[name],rounded(new/math.sqrt(2560))])
            s='suv_'+key
            w[s]=torch.cat([w[s],w[s].new_ones(4*width)])
        return w
    def recipe(self,amp=.8,ridge=.001,control='donor',seed=72,sharp=14.,width=256,mix=1.,interaction=.65,**_):
        w=self.graft(amp,control,seed,sharp,width,interaction)
        z=self.act(self.h[self.train],w)
        base=self.base['down_proj.weight']
        z0=z[:,:7168]
        r=self.dest[self.train]-(z0@base[:1034].T).float()
        kernels=[]
        for i in range(4):
            sel=self.m[self.train]==i
            b=z[sel,7168+i*width:7168+(i+1)*width].float()
            t=r[sel]
            # Only solve for dedicated coordinates. Emit pixels or samples directly in the native FFN.
            if i<2:t=t[:,:10]
            elif i==2:t=t[:,10:266]
            else:t=t[:,10:]
            lam=ridge if i<2 else (.00005 if i==2 else .0000004)
            op=t.T@inverse(b,None,lam)
            matrix=base.new_zeros((2560,width))
            j=0 if i<2 else 10
            matrix[j:j+len(t.T)]=rounded(op*mix)
            kernels.append(matrix)
        w['down_proj.weight']=torch.cat([base,*kernels],dim=1)
        need(all(torch.isfinite(x).all() for x in w.values()),'storage overflow')
        return w
    def ablate(self,w):
        # Reverse precisely the new synapses while keeping all tensors the same size.
        return {k:(torch.cat((a[:,:7168],torch.zeros_like(a[:,7168:])),1) if k=='down_proj.weight' else torch.cat((a[:7168],torch.zeros_like(a[7168:])),0))for k,a in w.items()}

@torch.no_grad()
def main():
    b=setup()
    for x in [b.h[b.train],b.h[b.val],b.a,b.t]:
        pred=x@b.plane.T
        print('key',pred.max(1).values.quantile(torch.tensor([0.,.05,.25,.5,.95,1.],device='cuda')).tolist())
    for amp in [.25,1.,4.,12.]:
        for c in ['donor','random']:
            w=b.recipe(amp,.02,c,sharp=24)
            y=b.final(b.t,w)
            print(amp,c,compact(b.scores(w,'fit')),compact(b.scores(w,'validation')),'text',round((b.ref-y).norm(dim=1).mean().item(),7),round((b.ref-y).norm(dim=1).max().item(),6),'delta',[round(float((w[k][7168:] if k!='down_proj.weight' else w[k][:,7168:]).float().norm()/v.float().norm()),3)for k,v in b.base.items()])
if __name__=='__main__':main()
