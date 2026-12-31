"""Identify features in a local encoder or decoder and fit a portable low-rank class head."""
from __future__ import annotations
from workshop_core.common import as_int,require
from workshop_core.text_model import encode,inference
from workshop_core.teacher import stage_readout
from workshop_lab.frontier.readout import fit_head,predict

__all__=["extract","flat","fit_head","predict","stage_readout"]


def flat(groups):
    """Flatten each group in input order, without assuming a fixed class count."""
    return [value for group in groups for value in group]


def extract(model,tok,texts,layers,*,batch_size=24,pool="mean",normalize=True):
    """Capture masked last or mean pooled hidden states. No implicit truncation.

    Layer zero is the embeddings on most standard architectures. For a
    sequence-to-sequence model this reads the encoder. Results are CPU tensors.
    """
    import inspect
    as_int(batch_size,"batch size",1)
    texts=list(texts)
    layers=list(layers)
    require(texts and layers and all(type(k)is int for k in layers)and len(layers)==len(set(layers)),
            "Supply texts and distinct hidden layer numbers")
    require(pool in ("last","mean")and type(normalize)is bool,"Unknown pooling policy")
    encoder=model.get_encoder() if getattr(model.config,"is_encoder_decoder",False) else model
    chunks={i:[]for i in layers}
    with inference(model,tok,left=False)as torch:
        for j in range(0,len(texts),batch_size):
            ids,mask=encode(model,tok,texts[j:j+batch_size])
            options={"use_cache":False}if "use_cache"in inspect.signature(encoder.forward).parameters else {}
            states=encoder(input_ids=ids,attention_mask=mask,output_hidden_states=True,
                           return_dict=True,**options).hidden_states
            for k in layers:
                require(states and -len(states)<=k<len(states),"Unknown hidden layer")
                h=states[k].float()
                m=mask.to(h.device)
                if pool=="last":
                    index=(m*torch.arange(m.shape[1],device=h.device)).amax(1)
                    value=h[torch.arange(len(h),device=h.device),index.long()]
                else:
                    value=(h*m.unsqueeze(-1)).sum(1)/m.sum(1,keepdim=True)
                require(bool(torch.isfinite(value).all()),"Invalid features")
                if normalize:value=torch.nn.functional.normalize(value,dim=1)
                chunks[k].append(value.detach().cpu())
    return {k:torch.cat(parts)for k,parts in chunks.items()}
