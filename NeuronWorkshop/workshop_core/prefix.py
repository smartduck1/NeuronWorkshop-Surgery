"""Speculative prefill with checked token boundaries and paired timing evidence.

A ticket is single-use because many decoder caches mutate during generation.
Call prepare when partial input is available and resume when the prompt closes.
A different encoding, checkpoint or context discards the draft. Validate each
runtime with benchmark before enabling the live path. Report prompt-close
latency separately from total work.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
from statistics import median
import time

import numpy as np

from .common import name_ok,as_int,number,require,digest
from .edits import numeric


def _ids(values):
    values=tuple(values)
    require(values and all(type(t)is int and 0<=t<1<<63 for t in values),"Expected nonempty integer token IDs")
    return values


@dataclass(repr=False)
class Ticket:
    """Volatile cache for one session. Never serialize or share cache contents."""
    identity:str
    prefix:tuple
    state:object
    spent:bool=False

    def discard(self):
        self.spent=True
        self.state=None
        self.prefix=()


def prepare(encoded,identity,prefill,*,reserve=1):
    """Cache a partial encoding except its uncommitted tail.

    Use an identity derived from exact weights, tokenizer, runtime settings,
    position policy and conversation. The caller supplies per-session isolation.
    """
    identity=name_ok(identity)
    tokens=_ids(encoded)
    keep=max(0,len(tokens)-as_int(reserve,"reserved tokens"))
    prefix=tokens[:keep]
    state=prefill(prefix)if prefix else None
    require(not prefix or state is not None,"Prefill did not return a cache")
    return Ticket(identity,prefix,state)


def resume(ticket,encoded,identity,continue_from):
    """Use only an exact token prefix of the final input. Otherwise start cold.

    continue_from(state, suffix, offset) must support state=None. A nonempty
    suffix is required to produce the first next-token distribution.
    """
    require(isinstance(ticket,Ticket) and not ticket.spent,"Use a new prefix ticket")
    state,prefix,stamp=ticket.state,ticket.prefix,ticket.identity
    ticket.discard()
    tokens=_ids(encoded)
    if stamp!=name_ok(identity):reason="checkpoint or context changed"
    elif not prefix:reason="no stable prefix"
    elif len(tokens)<=len(prefix):reason="no uncached suffix"
    elif tokens[:len(prefix)]!=prefix:reason="prefix changed"
    else:reason="matched"
    n=len(prefix)if reason=="matched"else 0
    value=continue_from(state if n else None,tokens[n:],n)
    return value,dict(reused=n,prompt_tokens=len(tokens),remaining=len(tokens)-n,reason=reason)


def _time(call,sync):
    sync()
    start=time.perf_counter_ns()
    answer=call()
    sync()
    return answer,(time.perf_counter_ns()-start)/1.e6


def benchmark(cases,encode,prefill,continue_from,*,identity,repeats=5,reserve=1,warmup=1,
              synchronize=lambda:None,tolerance=1.e-5):
    """Compare cold and prepared runs in alternating order, verifying every decoder step.

    cases contains {id, draft, final}. encode converts the prompt to a sequence
    of token IDs. continue_from returns a finite [step, vocabulary] logit array
    for free greedy generation. No answer strings or prompts enter the report.
    Encoding and loading are outside the reported latency. A missed prefix
    still contributes to total measurements. Timing is local performance data.
    """
    name_ok(identity)
    as_int(repeats,"repeats",2,1024)
    as_int(warmup,"warmup",0,100)
    require(number(tolerance)>=0,"Set a nonnegative absolute tolerance")
    from .common import keys
    data=[]
    ids=set()
    require(isinstance(cases,list)and cases,"Supply prompt cases")
    for case in cases:
        keys(case,["id","draft","final"])
        key=name_ok(case["id"])
        require(key not in ids,"Repeated prompt ID")
        ids.add(key)
        stamp=digest([identity,key])
        draft,full=map(lambda k:_ids(encode(case[k])),["draft","final"])
        cold_ids=None
        warmup_ok=True
        for j in range(-warmup,repeats):
            def cold():
                return _time(lambda:continue_from(None,full,0),synchronize)
            def warm():
                t,p=_time(lambda:prepare(draft,stamp,prefill,reserve=reserve),synchronize)
                (v,r),s=_time(lambda:resume(t,full,stamp,continue_from),synchronize)
                return v,r,p,s
            if j%2:
                right,info,pre,post=warm()
                left,base=cold()
            else:
                left,base=cold()
                right,info,pre,post=warm()
            a,b=numeric(left,np.float64),numeric(right,np.float64)
            require(a.ndim==b.ndim==2 and a.shape[1]==b.shape[1]>=2,"Use step by vocabulary logits")
            x,y=a.argmax(1).tolist(),b.argmax(1).tolist()
            first=next((i for i,(s,t)in enumerate(zip(x,y))if s!=t),None)
            if first is None and len(x)!=len(y):first=min(len(x),len(y))
            size=min(len(x),len(y))
            error=float(np.abs(a[:size]-b[:size]).max())
            require(math.isfinite(error),"Invalid comparison scale")
            if j<0:
                warmup_ok=warmup_ok and x==y and error<=tolerance
                continue
            if cold_ids is None:cold_ids=x
            data.append(dict(id=key,repeat=j,warmup_ok=warmup_ok,**info,matched=x==y,stable=x==cold_ids,
                    first_difference=first,logit_error=error,exact=bool(np.array_equal(a,b)),
                    cold_ms=base,prefill_ms=pre,remaining_ms=post,total_ms=pre+post))
    def mid(k):return median(row[k]for row in data)
    cold=mid("cold_ms")
    return dict(type="workshop.prefix.v1",identity=identity,repeats=repeats,examples=len(cases),
            matched=all(r["matched"]for r in data),stable=all(r["stable"]for r in data),
            exact=all(r["exact"]for r in data),tolerance=tolerance,
            within_tolerance=all(r["logit_error"]<=tolerance for r in data),
            verified=any(r["reused"]>0 for r in data) and all(r["warmup_ok"]and r["matched"]and r["stable"]and r["logit_error"]<=tolerance for r in data),
            reused=sum(r["reused"]>0 for r in data),calls=len(data),cold_ms=cold,
            prefill_ms=mid("prefill_ms"),remaining_ms=mid("remaining_ms"),total_ms=mid("total_ms"),
            median_saved_ms=median(r["cold_ms"]-r["remaining_ms"]for r in data),
            median_net_ms=median(r["cold_ms"]-r["total_ms"]for r in data),measurements=data)


def transformer(model,tokenizer,cases,*,identity,max_tokens=8,max_scores=8_000_000,**settings):
    """Benchmark a local decoder-only Transformer with actual past_key_values.

    Each case uses a fresh prefill and greedy decoding stops on EOS. The full
    decoder prefix and tokenized suffix must agree for reuse. Separate calls
    never share cache state.
    """
    from .text_model import inference,_value
    require(not model.config.is_encoder_decoder,"Select a decoder-only Transformer")
    as_int(max_tokens,"generation steps",1,256)
    as_int(max_scores,"logit budget",1)
    device=model.get_input_embeddings().weight.device
    stop=_value(model,"eos_token_id")
    if stop is None:stop=tokenizer.eos_token_id
    endings={stop}if type(stop)is int else set(stop or [])
    with inference(model,tokenizer,left=True)as torch:
        def encode(text):
            require(isinstance(text,str)and text,"Use a nonempty draft and final prompt")
            return tokenizer.encode(text,add_special_tokens=True)
        def sync():
            if device.type=="cuda":torch.cuda.synchronize(device)
            if device.type=="mps":torch.mps.synchronize()
        import inspect
        cache_name="cache" if "cache"in inspect.signature(model.forward).parameters else "past_key_values"
        def step(tokens,offset,state=None):
            length=offset+len(tokens)
            value=model(input_ids=torch.tensor([tokens],dtype=torch.long,device=device),
               attention_mask=torch.ones(1,length,dtype=torch.long,device=device),
               use_cache=True,return_dict=True,**({cache_name:state}if state is not None else {}))
            cache=getattr(value,"cache",None)
            if cache is None:cache=getattr(value,"past_key_values",None)
            require(cache is not None,"The model did not produce reusable keys and values")
            return value,cache
        def prefill(prefix):
            return step(prefix,0)[1]
        def generate(state,suffix,offset):
            scores=[]
            for i in range(max_tokens):
                out,state=step(suffix,offset,state)
                logits=out.logits[0,-1].detach()
                require(logits.numel()*max_tokens<=max_scores,"Choose fewer steps or a larger score budget")
                scores.append(logits.float().clone())
                token=int(logits.argmax())
                if token in endings:break
                offset+=len(suffix)
                suffix=(token,)
            return torch.stack(scores).cpu().numpy()
        return benchmark(cases,encode,prefill,generate,identity=identity,synchronize=sync,**settings)


def probe(project,revision,cases,*,device="cpu",scratch=None,**options):
    """Time one immutable revision, validate saved files and discard all caches."""
    import tempfile
    from pathlib import Path
    from .text_model import checkpoint
    project.verify_base()
    with tempfile.TemporaryDirectory(prefix="nw-prefix-",dir=scratch)as tmp:
        fresh=project._materialize(revision,Path(tmp)/"model")
        snapshot=fresh.snapshot()
        model,tok=checkpoint(fresh.path,device)
        try:
            info=transformer(model,tok,cases,identity=digest([snapshot,device,options]),**options)
        finally:
            del model,tok
        project._check_materialized(fresh,snapshot)
    project.verify_base()
    return dict(info,revision=revision,base=project.base_id)
