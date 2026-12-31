"""Local causal and encoder-decoder probes. Never send a solution to a free-generation trial."""
from __future__ import annotations

from contextlib import contextmanager
import inspect
from pathlib import Path

from .common import as_int,name_ok,optional,require


def checkpoint(path,device="cpu"):
    """Load a local standard architecture with a tokenizer and SafeTensors weights."""
    root=Path(path)
    require(root.is_dir(),"Select a local SafeTensors model directory containing its tokenizer")
    hf=optional("transformers","transformers")
    torch=optional("torch","transformers")
    target=torch.device(name_ok(device))
    require(target.type!="meta","Choose an execution device with real storage")
    options=dict(local_files_only=True,trust_remote_code=False)
    config=hf.AutoConfig.from_pretrained(str(root),**options)
    net=hf.AutoModelForSeq2SeqLM if config.is_encoder_decoder else hf.AutoModelForCausalLM
    tok=hf.AutoTokenizer.from_pretrained(str(root),**options)
    model=net.from_pretrained(str(root),config=config,use_safetensors=True,**options).to(target).eval()
    return model,tok


@contextmanager
def inference(model,tok,*,left):
    """Temporarily switch to eval, restoring mixed training flags and tokenizer choices."""
    torch=optional("torch","transformers")
    modes=[(m,m.training)for m in model.modules()]
    side=tok.padding_side
    pad=tok.pad_token
    try:
        model.eval()
        if tok.pad_token_id is None:
            require(tok.eos_token_id is not None,"Provide a pad or EOS token")
            tok.pad_token=tok.eos_token
        tok.padding_side="left" if left else "right"
        with torch.inference_mode():
            yield torch
    finally:
        for m,state in modes:m.training=state
        tok.padding_side=side
        if tok.pad_token!=pad:tok.pad_token=pad


def encode(model,tok,texts):
    require(texts and all(isinstance(v,str)for v in texts),"Supply prompt strings")
    batch=tok(list(texts),padding=True,return_tensors="pt",truncation=False)
    device=model.get_input_embeddings().weight.device
    ids=batch["input_ids"].to(device)
    mask=batch["attention_mask"].to(device)
    require(ids.ndim==2 and ids.shape==mask.shape and bool(mask.any(1).all()),"Cannot grade an empty input")
    return ids,mask


def _value(model,key):
    for cfg in (getattr(model,"generation_config",None),model.config):
        v=getattr(cfg,key,None)
        if v is not None:return v


def start_sequence(model,ids):
    value=_value(model,"decoder_start_token_id")
    if value is None:value=_value(model,"bos_token_id")
    require(type(value)is int and value>=0,"Set a decoder start token")
    return ids.new_full((len(ids),1),value)


def forward(model,ids,mask,*,encoder=None,hidden=False):
    """Full prefix pass. Padding contributes no positions to a causal prompt."""
    if encoder is not None:
        inputs,attention=encoder
        return model(input_ids=inputs,attention_mask=attention,decoder_input_ids=ids,
                     decoder_attention_mask=mask,use_cache=False,return_dict=True,output_hidden_states=hidden)
    extra={}
    if "position_ids" in inspect.signature(model.forward).parameters:
        extra["position_ids"]=(mask.long().cumsum(-1)-1).masked_fill(mask==0,0)
    return model(input_ids=ids,attention_mask=mask,use_cache=False,return_dict=True,
                 output_hidden_states=hidden,**extra)


def _states(output,layers,mask):
    observations=[]
    for layer in layers:
        kind,sep,index=layer.partition(".")
        require(sep and index.lstrip("-").isdecimal()and kind in ("encoder","decoder"),
                "Choose encoder.N or decoder.N layer numbers")
        rows=getattr(output,kind+"_hidden_states",None)
        if rows is None and kind=="decoder":rows=getattr(output,"hidden_states",None)
        i=int(index)
        require(rows and -len(rows)<=i<len(rows),f"Missing layer {layer}")
        values=rows[i].float()
        if kind=="encoder":
            w=mask.to(values.device).unsqueeze(-1)
            values=(values*w).sum(1)/w.sum(1)
        else:
            values=values[:,-1]
        observations.append((layer,values.cpu().tolist()))
    return observations


def greedy(model,tok,request,*,max_tokens=64,layers=()):
    """Generate freely and record the top two scores on each matched prefix.

    For encoder-decoder architectures decoding starts with the configured
    decoder start token. Optional hidden states are from the first decision.
    Generation configurations that would force tokens or sample are ignored.
    """
    from .runners import batches,response
    as_int(max_tokens,"generation budget",1,4096)
    require(type(layers)in (list,tuple) and all(type(v)is str for v in layers)
            and len(set(layers))==len(layers),"Use distinct capture names")
    stop=_value(model,"eos_token_id")
    if stop is None:stop=tok.eos_token_id
    ends={stop}if type(stop)is int else set(stop or [])
    require(ends and all(type(t)is int and t>=0 for t in ends),"An explicit EOS is required")
    rows=[]
    paired=bool(model.config.is_encoder_decoder)
    with inference(model,tok,left=not paired)as torch:
        for items in batches(request):
            ids,mask=encode(model,tok,[v["input"]for v in items])
            prompts=[t[m.bool()].tolist()for t,m in zip(ids,mask)]
            encoder=None
            if paired:
                encoder=(ids,mask)
                ids=start_sequence(model,ids)
                mask=torch.ones_like(ids)
            answers=[[]for _ in items]
            scores=[[]for _ in items]
            done=set()
            observations=[]
            for k in range(max_tokens):
                out=forward(model,ids,mask,encoder=encoder,hidden=bool(layers and k==0))
                vals=out.logits[:,-1].float()
                if layers and not k:
                    observations=_states(out,layers,encoder[1]if paired else mask)
                del out
                require(bool(torch.isfinite(vals).all())and vals.shape[1]>=2,"Invalid logits")
                choice=vals.argmax(1)
                active=torch.ones_like(choice)
                for i,v in enumerate(choice.tolist()):
                    if i in done:
                        choice[i]=tok.pad_token_id
                        active[i]=0
                        continue
                    answers[i].append(v)
                    top=vals[i].topk(2)
                    q=next(int(j)for j in top.indices.tolist()if j!=v)
                    scores[i].append(dict(k=k,preferred=v,emitted=v,second=q,logits=[float(vals[i,v]),float(vals[i,q])]))
                    if v in ends:done.add(i)
                if len(done)==len(items):break
                ids=torch.cat([ids,choice[:,None].to(ids.device)],1)
                mask=torch.cat([mask,active[:,None].to(mask.device)],1)
            for i,item in enumerate(items):
                seq=answers[i]
                row=dict(id=item["id"],tokens=seq,prompt_ids=prompts[i],scores=scores[i],
                         pieces=[str(v) for v in tok.convert_ids_to_tokens(seq)],
                         answer=tok.decode(seq,skip_special_tokens=True),
                         stop="stop" if i in done else "length")
                if observations:row["trace"]=[dict(layer=tag,values=v[i]) for tag,v in observations]
                rows.append(row)
    return response(request,rows)


def read_head(model,tok,prompts,codes=None,*,batch_size=16,head=None):
    """Read one head input and score vector per prompt, or two with a supplied teacher token.

    Teacher token observations are diagnostics. They are never free-generation evidence.
    """
    as_int(batch_size,"batch size",1)
    xs,logits=[],[]
    seq2seq=bool(model.config.is_encoder_decoder)
    prompts=list(prompts)
    require(prompts,"Provide text")
    layer=model.get_output_embeddings()if head is None else model.get_submodule(head)
    require(layer is not None,"No output layer. Supply head=module_name")
    with inference(model,tok,left=not seq2seq)as torch:
        if codes is not None:
            codes=torch.as_tensor(codes)
            require(codes.shape==(len(prompts),) and codes.dtype in (torch.int32,torch.int64)
                    and bool((codes>=0).all()),"Supply one teacher token ID per prompt")
        captured=[]
        def capture(module,args):
            require(args and args[0].ndim==3,"Expected [batch,position,feature] readout input")
            captured.append(args[0][:,-1].detach().cpu().float().clone())
        hook=layer.register_forward_pre_hook(capture)
        try:
            for start in range(0,len(prompts),batch_size):
                ids,mask=encode(model,tok,prompts[start:start+batch_size])
                encoder=None
                if seq2seq:
                    encoder=(ids,mask)
                    ids=start_sequence(model,ids)
                    mask=torch.ones_like(ids)
                batch_x,batch_y=[],[]
                for step in range(1 if codes is None else 2):
                    captured.clear()
                    if step:
                        extra=codes[start:start+len(ids),None].to(ids)
                        ids=torch.cat([ids,extra],1)
                        mask=torch.cat([mask,torch.ones_like(mask[:,:1])],1)
                    y=forward(model,ids,mask,encoder=encoder).logits
                    require(len(captured)==1,"Expected a single head call per forward pass")
                    batch_x.append(captured[0])
                    batch_y.append(y[:,-1].detach().cpu().float().clone())
                for dest,values in ((xs,batch_x),(logits,batch_y)):
                    v=torch.stack(values,1).flatten(0,1)
                    require(bool(torch.isfinite(v).all()),"Invalid head observation")
                    dest.append(v)
        finally:
            hook.remove()
    return torch.cat(xs),torch.cat(logits)
