"""An experimental shared-weight audiovisual network for training and causal probes.

Provide a width-preserving feed-forward block. The same block is registered
once and reused across all phases. Audio and visual readout weights double
as input weights through transposition. All computation lives in forward.
The new layers require training. Coupling and gradients do not prove useful
prediction, hearing or scene understanding.
"""
from __future__ import annotations

import copy
from dataclasses import asdict
import torch
from torch import nn
from torch.nn import functional as F
from workshop_core.common import as_int, require
from workshop_lab.mind.inner195 import Inner
from .echo197 import Temporal, revise
from .fall197 import Fall
from .future197 import Future
from .transfer197 import Transport
from .revise197 import Revision
from .layout import Layout


class SharedRollout(nn.Module):
    """One checkpoint with shared dense weights, tied input and output maps, and internal feedback.

    Video input is BTHWC in [0,255]. Optional observed sound is a B by T
    normalized mono waveform. A result contains predicted frames and a log
    magnitude spectrum. Pass return_steps=True for intermediate hypotheses.
    Specify the exact architecture again when loading a state dictionary.
    """
    def __init__(self,block,*,width,layout=Layout(),window=256,clone=True,query_chunk=512):
        super().__init__()
        require(isinstance(block,nn.Module)and type(clone)is bool,"Supply a torch module")
        self.width=as_int(width,"width",1)
        self.layout=layout if isinstance(layout,Layout)else Layout(**layout)
        self.window=as_int(window,"audio window",8)
        require(not self.window%2,"Choose an even audio window")
        self.shared=copy.deepcopy(block)if clone else block
        self.query_chunk=query_chunk
        spec=self.layout
        self.spatial=Fall(width=width,layout=spec)
        self.temporal=Temporal(width=width,layout=spec)
        self.propose=Future(width=width,layout=spec)
        self.transport=Transport(width=width,layout=spec,query_chunk=query_chunk)
        self.revise=Revision(layout=spec)
        # The projections are used directly in both directions. Neither
        # transpose is registered or optimized as a second set of parameters.
        self.sound=nn.Linear(spec.spectrum[0]*spec.spectrum[1],width,bias=False)
        self.context=nn.Linear(spec.maps*spec.pixels+2*spec.bins,width,bias=False)
        self.vision=nn.Linear(16*spec.channels,width,bias=False)
        self.scale=nn.Parameter(torch.tensor([.1,.1,.1]))
        self.register_buffer("window_fn",torch.hann_window(window),persistent=False)

    def configuration(self):
        """JSON-compatible constructor arguments, excluding the caller's block."""
        return dict(width=self.width,layout=asdict(self.layout),window=self.window,query_chunk=self.query_chunk)

    def measure_sound(self,audio):
        """Project waveform observations into the same frequency-time grid as the prediction."""
        require(audio.ndim==2 and audio.numel()and audio.is_floating_point()
                and torch.isfinite(audio).all(),"Expected finite mono waveforms")
        z=torch.stft(audio.float(),self.window,self.window//4,window=self.window_fn.float(),
                     pad_mode="constant",return_complex=True).abs().clamp_min(1e-6)
        return F.adaptive_avg_pool2d(z.log()[:,None],self.layout.spectrum)[:,0]

    def forward(self,video,audio=None,*,hidden=None,steps=2,mode="full",return_steps=False):
        """Use observed prefixes only. No future labels, text prompts or external engines are inputs.

        Controls include no_sound, no_feedback and shuffle_sound. They work
        on temporary activation paths and never overwrite learned weights.
        """
        as_int(steps,"revision count",1,64)
        require(mode in ("full","no_sound","no_feedback","shuffle_sound"),"Unknown control")
        spec=self.layout
        spec.check(video)
        n=len(video)
        first=self.spatial(self.shared,video)
        timing=self.temporal(self.shared,video)
        spectrum,activity,energy,clock=revise(first,timing)
        activity=activity-activity.mean(-1,keepdim=True)
        base=torch.cat((activity.flatten(1),clock.log_softmax(1),energy),dim=1)
        if hidden is None:hidden=base.new_zeros(n,self.width)
        require(hidden.shape==(n,self.width)and torch.isfinite(hidden).all(),"Invalid hidden state")
        observed=None
        if audio is not None:
            require(len(audio)==n,"Unmatched sound")
            observed=self.measure_sound(audio)
        if mode=="shuffle_sound":
            require(n>1 and observed is not None,"Supply at least two observed waveforms")
            observed=observed.roll(1,0)
        if mode=="no_sound":observed=None
        state=hidden.to(base)
        feedback=torch.zeros_like(state)
        log=[]
        anchor=spectrum
        for _ in range(steps):
            actual=self.sound(observed.flatten(1))if observed is not None else 0.
            predicted=self.sound(spectrum.flatten(1))
            current=self.context(base)+predicted+actual+state+feedback
            state=Inner.cross(self.shared,current)/max(1.,self.width**.5)
            auditory=F.linear(state,self.sound.weight.T).reshape_as(anchor)
            spectrum=anchor+self.scale[0]*auditory
            latent=base+self.scale[1]*F.linear(state,self.context.weight.T)
            maps,times=latent.split((spec.maps*spec.pixels,2*spec.bins),1)
            cues=(maps.reshape(n,spec.maps,*spec.grid),times)
            a=self.propose(self.shared,video,cues)
            b=self.transport(self.shared,video,cues)
            frames,mix=self.revise(video,a,b,cues)
            discrepancy=(frames.mean(1)-video[:,-1].float()/255.).permute(0,3,1,2)
            if mode!="no_feedback":
                feedback=self.scale[2]*self.vision(F.adaptive_avg_pool2d(discrepancy,4).flatten(1))
            if return_steps:log.append(dict(frames=frames,log_spectrum=spectrum,hidden=state,weights=mix))
        require(all(torch.isfinite(x).all()for x in (frames,spectrum,state)),"Nonfinite audiovisual rollout")
        output=dict(frames=frames,log_spectrum=spectrum,hidden=state)
        if return_steps:output["steps"]=log
        return output


__all__=["SharedRollout"]
