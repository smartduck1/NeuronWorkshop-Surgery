"""One explicit contract for shared visual, temporal and audio prediction layers."""
from __future__ import annotations
from dataclasses import dataclass
import torch
import torch.nn.functional as F
from workshop_core.common import require,as_int


@dataclass(frozen=True)
class Layout:
    """Network dimensions. The observed frames can have any nonempty spatial size.

    grid specifies latent rows and columns. Native predictions are produced
    at four times the grid resolution and returned at the original frame size.
    Use the same layout to construct and reload every participating module.
    """
    frames:int=11
    channels:int=3
    horizon:int=3
    grid:tuple[int,int]=(18,32)
    maps:int=6
    bins:int=20
    spectrum:tuple[int,int]=(32,50)

    def __post_init__(self):
        as_int(self.frames,"maximum sequence",2)
        for tag in ("channels","horizon","maps","bins"):
            as_int(getattr(self,tag),tag,1)
        for tag in ("grid","spectrum"):
            value=getattr(self,tag)
            require(type(value)in(tuple,list)and len(value)==2,"Provide two dimensions for "+tag)
            object.__setattr__(self,tag,tuple(as_int(k,tag,2)for k in value))

    @property
    def size(self):
        return tuple(k*4 for k in self.grid)

    @property
    def pixels(self):
        return self.grid[0]*self.grid[1]

    @property
    def pooled(self):
        return (self.grid[0]//2)*(self.grid[1]//2)

    def check(self,video):
        """Validate nonempty batch, time, height, width and channels in [0,255]."""
        require(video.ndim==5 and video.numel() and 2<=video.shape[1]<=self.frames
            and video.shape[-1]==self.channels and torch.isfinite(video).all()
            and video.min()>=0 and video.max()<=255,"Invalid BTHWC frame sequence")

    def encode(self,video):
        self.check(video)
        x=video.float().permute(0,1,4,2,3)/255.
        if tuple(x.shape[-2:])!=self.size:
            grid=F.interpolate(x.flatten(0,1),size=self.size,mode="bilinear",align_corners=False)
            x=grid.view(*x.shape[:3],*self.size)
        return x

    def differences(self,x):
        gray=x.mean(2)
        change=gray[:,2:]-gray[:,1:-1]
        n=self.frames-x.shape[1]
        if n:return torch.cat((change,x.new_zeros((len(x),n,*x.shape[-2:]))),1)
        return change

    def resize(self,video,target):
        """Resample a BTCHW prediction to the target height and width."""
        if tuple(video.shape[-2:])==tuple(target):return video
        out=F.interpolate(video.flatten(0,1),size=target,mode="bilinear",align_corners=False)
        return out.view(*video.shape[:3],*target)

    def validate_latent(self,latent,n,mode):
        activity,audio=latent
        require(activity.shape==(n,self.maps,*self.grid)and audio.shape==(n,2*self.bins)
                and torch.isfinite(activity).all()and torch.isfinite(audio).all(),"Latent layout mismatch")
        if mode in ("shuffle","audio"):
            require(n>1,"A shuffled control needs a second observation")


__all__=["Layout"]
