"""Sample delayed audio codes and score candidate conditions by teacher-forced likelihood.

Pass a decoder with input_ids, encoder_hidden_states and use_cache plus a
codec or object implementing decode(codes, [None]). No external model is
downloaded. Audio likelihood compares conditions within the model. It is
not a waveform inverse or evidence of human-like recognition.
"""
from __future__ import annotations
import torch
from workshop_core.common import require


def conditions(parts,h,*,width=None):
    """Project a host state into one or more decoder-conditioning vectors."""
    dec,codec,left,right=parts
    result=h.float()@left.to(h.device).float()@right.to(h.device).float()
    width=width or getattr(getattr(dec,"config",None),"hidden_size",None) or result.shape[-1]
    require(type(width)is int and width>0 and result.ndim==2 and len(h)>0 and
            result.shape[-1]%width==0 and torch.isfinite(result).all(),"Invalid conditioning maps")
    p=next(dec.parameters(),None)if hasattr(dec,"parameters")else None
    return result.reshape(len(h),-1,width).to(p if p is not None else h)


def waveform(codec,codes):
    result=codec.decode(codes[None],[None]).audio_values
    require(result.ndim==3 and len(result)==len(codes) and torch.isfinite(result).all(),"Invalid waveform")
    return result[:,0].float()


def compress(codec,audio,*,bandwidth=2.2):
    require(audio.ndim==2 and torch.isfinite(audio).all()and bandwidth>0,"Invalid audio")
    return codec.encode(audio[:,None].float(),bandwidth=bandwidth).audio_codes[0]


def _config(dec,books,pad):
    cfg=getattr(dec,"config",None)
    books=getattr(cfg,"num_codebooks",4) if books is None else books
    pad=getattr(cfg,"pad_token_id",None)if pad is None else pad
    if pad is None:pad=getattr(cfg,"vocab_size",2048)
    require(type(books)is int and books>=1 and type(pad)is int and pad>=0,"Supply codebook count and padding ID")
    return books,pad


@torch.no_grad()
def sample(parts,h,frames,seed,cfg=3.0,*,books=None,pad=None,width=None,top_k=200,cache=None):
    """Use a caller-selected cache field or recompute the prefix. No implicit device selection."""
    dec,codec,*_=parts
    books,pad=_config(dec,books,pad)
    require(type(frames)is int and frames>0 and type(top_k)is int and top_k>0,
            "Positive frame count and top-k required")
    n=len(h)
    z=conditions(parts,h,width=width)
    context=torch.cat([z,torch.zeros_like(z)],0)
    ids=torch.full((n,books,frames+books),pad,device=z.device,dtype=torch.long)
    rng=torch.Generator(device="cpu").manual_seed(seed)
    state=None
    for i in range(frames+books-1):
        source=ids[:,:,i:i+1] if state is not None else ids[:,:,:i+1]
        x=source.reshape(n*books,-1).repeat(2,1)
        kwargs={} if state is None else {cache:state}
        out=dec(input_ids=x,encoder_hidden_states=context,use_cache=cache is not None,**kwargs)
        if cache is not None:
            state=getattr(out,cache)
            require(state is not None,"Requested cache is unavailable")
        cond,uncond=out.logits[:,-1].float().chunk(2)
        logits=uncond+cfg*(cond-uncond)
        require(logits.ndim==2 and logits.shape[0]==n*books and torch.isfinite(logits).all(),"Bad token scores")
        if pad<logits.shape[-1]:logits[:,pad]=-torch.inf
        vals,ix=torch.topk(logits,min(top_k,logits.shape[-1]))
        require(torch.isfinite(vals[:,0]).all(),"No admissible codes")
        index=torch.multinomial(vals.cpu().softmax(1),1,generator=rng).to(z.device)
        choice=ix.gather(-1,index).reshape(n,books)
        for j in range(books):
            if 0<=i-j<frames:ids[:,j,i+1]=choice[:,j]
    codes=torch.stack([ids[:,j,j+1:j+1+frames]for j in range(books)],1)
    return waveform(codec,codes),codes


@torch.no_grad()
def listen(parts,h,codes,*,pad=None,width=None,batch=5):
    """Return mean log-likelihood per [audio item, candidate condition]."""
    dec=parts[0]
    require(codes.ndim==3 and codes.numel()>0 and codes.dtype==torch.long and
            type(batch)is int and batch>0,"Supply integer [recording,codebook,time] codes")
    z=conditions(parts,h,width=width)
    books,pad=_config(dec,codes.shape[1],pad)
    T=codes.shape[-1]
    score=[]
    for b in codes.to(z.device):
        src=torch.full((books,T+books),pad,device=z.device,dtype=torch.long)
        for k in range(books):src[k,k+1:k+1+T]=b[k]
        per=[]
        for ctx in z.split(batch):
            x=src[:,:-1].repeat(len(ctx),1)
            out=dec(input_ids=x,encoder_hidden_states=ctx,use_cache=False).logits
            out=out.reshape(len(ctx),books,T+books-1,-1)
            logits=torch.stack([out[:,k,k:k+T]for k in range(books)],1).float()
            require(b.min()>=0 and b.max()<logits.shape[-1] and not (b==pad).any(),"Bad observed codes")
            if pad<logits.shape[-1]:logits[:,:,:,pad]=-torch.inf
            prob=logits.log_softmax(-1).gather(-1,b[None,:,:,None].expand(len(ctx),-1,-1,1)).squeeze(-1)
            per.append(prob.mean((1,2)))
        score.append(torch.cat(per))
    result=torch.stack(score)
    require(torch.isfinite(result).all(),"Invalid likelihood")
    return result


__all__=["conditions","waveform","compress","sample","listen"]
