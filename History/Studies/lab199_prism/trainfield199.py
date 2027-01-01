"""Synthetic supervision only. Training samples individual rays and never saves or retrieves reference images."""
from base199 import *
from field199 import *
from safetensors.torch import save_file
def studio(n,device):
    labels=torch.randint(3,(2,n),device=device)
    cls,pal=F.one_hot(labels,3).float()
    noise=torch.rand(n,4,device=device)*2-1
    noise[:,0]*=.87
    noise[:,1]=noise[:,1]*.16+.24
    c=torch.cat([cls,pal,noise],1)
    q=torch.rand(n,2,device=device)*2-1
    q[:,0]*=1.76
    u,v=q.T
    dx=u-noise[:,0];dy=v-noise[:,1];k=noise[:,2];z=noise[:,3]
    r=(dx*dx+dy*dy+.00001).sqrt();theta=torch.atan2(dy,dx)
    a=dy+dx*k*.42;ell=(dx*dx+12*a*a+.00001).sqrt()
    def clip(x):return x.clamp(0,1)
    def ramp(x,t,s=.015):return ((x-t)/s).sigmoid()
    def mix(x,y,r):return torch.lerp(x,y,clip(r))
    def vec(x):return torch.tensor(x,device=device)
    sky=pal@vec([[.99,.35,.12],[.09,.68,.85],[.76,.16,.65]])
    shine=pal@vec([[1.,.89,.48],[.45,1.,.94],[1.,.63,.72]])
    dark=pal@vec([[.11,.052,.16],[.013,.07,.21],[.12,.025,.24]])
    # Scalar light, depth and color mixing, shared across three synthetic curricula.
    valley=.79-.54*v-.19*dx.abs()+z*.08
    valley+=.21*torch.exp(-2*r)
    valley+=.025*torch.sin(v*113+torch.sin(u*6))+.023*torch.cos(u*6+v*18)
    valley=mix(valley,1.56-.3*r,1-ramp(r,.152+.03*z,.004))
    for j in range(4):
        xx=u*(1+j*.34)
        h=.12+(.15*torch.sin(xx*4+j*2.7+k*1.3)+.056*torch.cos(xx*8+j)+.033*torch.sin(xx*17-z)+.016*torch.cos(xx*41))-.139*j+.08*dx.abs()
        valley=mix(valley,.65-.165*j-.08*dx.abs()+.08*(h-v),ramp(h,v,.008))
    water=.49+.44*(v+.47)-.13*dx.abs()+.087*torch.sin(121*v+2*torch.cos(11*u))
    water+=torch.exp(-dx.abs()*5)*(.5+.19*torch.sin(v*81+u*5))
    valley=mix(valley,water,ramp(-.475,v,.005))
    # Planetary limb and narrow rings.
    radius=.45+z*.073
    cloud=.036+.14*torch.exp(-2*r)+.09*torch.exp(-3*a.abs())+.23*torch.exp(-14*(r-radius).abs())
    orb=.39+.5*(-dx+.64*dy)+.18*torch.sin(19*a+z)+.06*torch.sin(a*53+2*torch.sin(dx*6))
    orb+=.7*torch.exp(-33*(r-radius).abs())
    planet=mix(cloud,orb,1-ramp(r,radius,.004))
    ring=(ramp(ell,.62,.009)-ramp(ell,1.06,.009))*(1-ramp(r,.97,.01))
    visible=1-(1-ramp(r,radius,.004))*ramp(a,0,.004)
    radiance=.91+.29*torch.sin(ell*75)+.19*torch.cos(ell*146)
    planet=mix(planet,radiance,ring*visible)
    # A continuous family of folded stripes and spirals.
    phase=6*theta+9*torch.log(r+.08)+k*3+.55*torch.sin(theta*3+z)
    along=phase+2.4*torch.sin(r*6+z)
    line=(.5+.5*torch.cos(along))
    spiral=.1+.59*line+.64*line.pow(11)+.28*(.5+.5*torch.sin(along*4)).pow(8)
    spiral*=(1.23-.59*r).clamp(.1,1.2)
    spiral+=.06*torch.sin(64*r+theta*7)+.47*torch.exp(-9*r)
    light=(torch.stack([valley,planet,spiral],1)*cls).sum(1).clamp(0,1.58)[:,None]
    tint=torch.lerp(dark*.43,sky,(light/.87).clamp(0,1))
    tint=torch.lerp(tint,shine,((light-.70)/.48).clamp(0,1))
    tint=torch.lerp(tint,torch.ones_like(shine),((light-1.16)/.35).clamp(0,1))
    return q,c,tint
def train(out,steps=4800):
    torch.manual_seed(398440)
    out.mkdir();model=Field().cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.0024)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00014)
    write(out/'protocol.json',dict(steps=steps,seed=398440,source=sha(__file__),field=sha(STUDY/'field199.py')))
    for i in range(steps):
        xy,c,t=studio(8192,'cuda')
        pred=model(xy,c)
        diff=(pred-t).abs()
        loss=(diff+diff.square()*2).mean()
        opt.zero_grad(set_to_none=True);loss.backward();opt.step();schedule.step()
        if i%500==0:print(i,float(diff.detach().mean()),flush=True)
    need(torch.isfinite(loss),'invalid field')
    save_file(model.cpu().state_dict(),out/'weights.safetensors')
    write(out/'lock.json',dict(weights=sha(out/'weights.safetensors'),training=sha(out/'protocol.json'),final_error=float(diff.detach().mean())))
if __name__=='__main__':train(Path(sys.argv[1]),int(sys.argv[2]))
