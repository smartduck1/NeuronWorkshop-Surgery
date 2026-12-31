"""Mix selected key and value states from previous transformer blocks."""

from __future__ import annotations


import math
import copy
from workshop_core.common import as_int,number,require


import torch

import torch.nn as nn

import torch.nn.functional as F


class WhiteMatterKVSourceMixer(nn.Module):
    """Cross-layer, past-token-only key and value source mixer.
    For each target layer `l` in 0..L-1, mixes hidden states from ALL L+1 depths (including
    top coda output `j=L`) using a content-dependent dynamic router whose bias starts at identity."""

    def __init__(
        self, num_layers: int, hidden_size: int, top_down_rank: int = 32, peak_logit: float = 4.0,
        *, attention_size: int = 64
    ):
        super().__init__()
        self.attention_size=as_int(attention_size,"attention width",1)
        as_int(top_down_rank,"router rank",1)
        as_int(num_layers,"layer count",1)
        as_int(hidden_size,"hidden width",1)
        number(peak_logit)
        self.num_layers = num_layers
        self.num_sources = num_layers + 1
        self.hidden_size = hidden_size
        init_bias = torch.zeros(num_layers, self.num_sources)
        for l in range(num_layers):
            init_bias[l, l] = peak_logit
        self.router_bias = nn.Parameter(init_bias)
        self.router_down = nn.Linear(hidden_size, top_down_rank, bias=False)
        self.router_up = nn.Linear(top_down_rank, num_layers * self.num_sources, bias=False)
        nn.init.zeros_(self.router_up.weight)
        self.top_down_gate = nn.Parameter(torch.full((num_layers,), 0.25))
        self.k_proj = nn.Linear(hidden_size, attention_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, attention_size, bias=False)
        self.q_proj = nn.Linear(hidden_size, attention_size, bias=False)
        self.o_proj = nn.Linear(attention_size, hidden_size, bias=False)
        nn.init.zeros_(self.o_proj.weight)

    def mix_weights(self, h_anchor: torch.Tensor) -> torch.Tensor:
        """h_anchor: [B, T, D] -> normalized cross-layer mixing weights [B, T, L, L+1]."""
        B, T, _ = h_anchor.shape
        dyn = self.router_up(F.silu(self.router_down(h_anchor))).view(
            B, T, self.num_layers, self.num_sources
        )
        logits = dyn + self.router_bias.view(1, 1, self.num_layers, self.num_sources)
        return F.softmax(logits, dim=-1)

    def strict_causal_top_down(
        self, h_layer: torch.Tensor, h_all_depths: torch.Tensor, layer_idx: int, *, attention_mask=None
    ) -> torch.Tensor:
        """Strict-causal cross-layer attention: token t at layer `layer_idx` reads ONLY past tokens
        0..t-1 from the dynamically mixed all-depth stack `h_all_depths` [B, T, L+1, D] (including deeper layers j > l!)."""
        B, T, D = h_layer.shape
        if not 0<=layer_idx<self.num_layers:raise ValueError("Unknown target layer")
        w = self.mix_weights(h_layer)[:, :, layer_idx, :]
        src = torch.einsum("bts,btsd->btd", w, h_all_depths)
        q = self.q_proj(h_layer)
        k = self.k_proj(src)
        v = self.v_proj(src)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(float(self.attention_size))
        positions=torch.arange(T,device=h_layer.device)
        valid=positions[:,None]>positions[None,:]
        if attention_mask is not None:
            present=attention_mask.bool()
            valid=valid & present[:,None,:] & present[:,:,None]
        # Empty contexts must produce both zero output and zero gradient.
        scores = torch.where(valid,scores,torch.finfo(scores.dtype).min)
        attn=F.softmax(scores,dim=-1)
        attn=torch.where(valid,attn,torch.zeros_like(attn))
        ctx = torch.matmul(attn, v)
        gate = torch.tanh(self.top_down_gate[layer_idx])
        return h_layer + gate * self.o_proj(ctx)


def train_hf_whitematter(mixer,training,validation,*,layer,steps=40,rate=.01,max_ratio=.2,
                         clip=1.,patience=None):
    """Fit a private copy on recorded training states and select against separate validation states.

    Each collection is a list of mappings with source [B,T,L+1,D], query and
    target [B,T,D], plus optional mask [B,T]. All states are detached. Apply
    the returned mixer in a forward graph, then validate or freeze the graph.
    """
    from workshop_core.common import sha
    require(isinstance(mixer,WhiteMatterKVSourceMixer),"Supply a mixer to copy")
    as_int(steps,"training steps",1)
    as_int(layer,"layer",0,mixer.num_layers-1)
    if patience is not None:as_int(patience,"patience",1)
    require(min(number(rate),number(max_ratio),number(clip))>0,"Set positive limits")
    model=copy.deepcopy(mixer)
    param=next(model.parameters())
    def prepare(rows):
        saved=[]
        keys=set()
        for row in rows:
            q,x,y=[torch.as_tensor(row[k]).detach().to(param).clone()for k in ("query","source","target")]
            require(q.ndim==3 and q.shape==y.shape and q.shape[-1]==model.hidden_size and
                    x.shape==(*q.shape[:2],model.num_sources,model.hidden_size) and q.shape[1]>1,
                    "Wrong sequence or hidden dimensions")
            mask=torch.as_tensor(row.get("mask",torch.ones(q.shape[:2])),device=param.device).bool()
            require(mask.shape==q.shape[:2] and bool(mask.any())and
                    all(bool(torch.isfinite(v).all())for v in (q,x,y)),"Invalid training states")
            for u,v,m in zip(q,x,mask,strict=True):
                require(int(m.sum())>=2,"Use at least two real tokens per training sequence")
                keys.add(sha(u[m].float().cpu().numpy().tobytes()+v[m].float().cpu().numpy().tobytes()))
            saved.append((q,x,y,mask))
        require(saved,"Supply a nonempty feature collection")
        return saved,keys
    train,a=prepare(training)
    check,b=prepare(validation)
    require(not a.intersection(b),"Training and selection examples overlap")
    def predict(row):
        q,x,y,mask=row
        est=model.strict_causal_top_down(q,x,layer,attention_mask=mask)
        return (est[mask]-y[mask]).square().mean(),est
    @torch.no_grad()
    def measure(data):
        worst=0.
        mse=0.
        total=0
        for r in data:
            q,_,_,mask=r
            loss,z=predict(r)
            count=int(mask.sum())
            ratio=(z-q).float().norm(dim=-1)/q.float().norm(dim=-1).clamp_min(1.e-8)
            require(bool(torch.isfinite(z).all())and bool(torch.isfinite(loss))and bool(torch.isfinite(ratio).all()),
                    "Nonfinite mixer proposal")
            worst=max(worst,float(ratio[mask].max()))
            mse+=float(loss)*count
            total+=count
        return mse/total,worst
    model.eval()
    start,ratio=measure(check)
    require(max(ratio,measure(train)[1])<=max_ratio,"Original mixer exceeds the chosen injection limit")
    original=copy.deepcopy(model.state_dict())
    optimum=original
    best=start
    chosen=0
    trace=[]
    optimizer=torch.optim.AdamW(model.parameters(),lr=rate,weight_decay=0.)
    for index in range(1,steps+1):
        optimizer.zero_grad(set_to_none=True)
        loss,_=predict(train[(index-1)%len(train)])
        loss.backward()
        grad=nn.utils.clip_grad_norm_(model.parameters(),clip,error_if_nonfinite=True)
        optimizer.step()
        train_mse,fit_ratio=measure(train)
        cost,seen_ratio=measure(check)
        high=max(fit_ratio,seen_ratio)
        trace.append(dict(step=index,training=train_mse,validation=cost,peak_ratio=high,
                          gradient=float(grad),within_limit=high<=max_ratio))
        if high<=max_ratio and cost<best:
            best=cost
            chosen=index
            optimum=copy.deepcopy(model.state_dict())
        if patience is not None and index-chosen>=patience:break
    model.load_state_dict(optimum)
    model.zero_grad(set_to_none=True)
    return model,dict(initial=start,selected=best,step=chosen,improved=chosen>0,
                      limit=max_ratio,trace=trace,graded=False)
