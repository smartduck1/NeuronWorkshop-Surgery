"""Discover conventional transformer blocks or accept explicit module paths. No host loading."""
from __future__ import annotations
import re
from .wsp_factors import new_file

LAYER_RE=re.compile(r"(?:^|[.])(?:layers?|blocks?|h|stages|resblocks|transformer_blocks)\.(\d+)(?:\.|$)")


def _write_fresh(data,path,metadata=None):
    from safetensors.torch import save_file
    import torch
    if not data or any(t.is_floating_point() and not torch.isfinite(t).all() for t in data.values()):
        raise ValueError("Cannot write an empty or nonfinite adapter")
    with new_file(path) as tmp:
        save_file(data,tmp,metadata=metadata)


def _torch_fresh(data,path):
    import torch
    with new_file(path) as tmp:
        torch.save(data,tmp)


def _find_layers(model,path=None):
    import torch
    if path is not None:
        blocks=model.get_submodule(path)
        if not isinstance(blocks,(torch.nn.ModuleList,torch.nn.Sequential)) or not len(blocks):
            raise ValueError("Expected a nonempty ModuleList or Sequential")
        return blocks,path
    conventional={"layers","layer","h","blocks","block","transformer_blocks","resblocks","stages"}
    options=[(block,name) for name,block in model.named_modules()
             if isinstance(block,torch.nn.ModuleList) and len(block)]
    preferred=[(b,n) for b,n in options if n.split(".")[-1] in conventional]
    choices=preferred or options
    if len(choices)!=1:
        raise ValueError("Select the block list explicitly. Candidates: "+str([name for _,name in choices]))
    return choices[0]


def _find_lm_head(model,name=None):
    if name is not None:
        return model.get_submodule(name)
    fn=getattr(model,"get_output_embeddings",None)
    if callable(fn):
        head=fn()
        if head is not None:
            return head
    names=("lm_head","classifier","output_projection","head","readout")
    hits=[m for n,m in model.named_modules()if n in names and hasattr(m,"weight")]
    if len(hits)!=1:
        raise ValueError("Name the output module explicitly")
    return hits[0]


def discover(model,*,blocks=None,head=None):
    """Return a block sequence, its path and a readout module for a model supplied by the caller."""
    seq,key=_find_layers(model,blocks)
    return seq,key,_find_lm_head(model,head)


def projections(model,*,role="attention",layers=None,names=None,include_vision=True):
    """Discover eligible untied linear projections. Explicit names bypass naming conventions."""
    import torch
    from .wsp_surgery import exclusive_weight
    allowed=None if layers is None else set(layers)
    selected=None if names is None else set(names)
    if allowed is not None and any(type(n)is not int or n<0 for n in allowed):
        raise ValueError("Use nonnegative layer numbers")
    if selected is not None and (not selected or not all(isinstance(n,str) and n for n in selected)):
        raise ValueError("Select modules by their full names")
    if role not in ("attention","output","all"):
        raise ValueError("Invalid projection role")
    result=[]
    for name,layer in model.named_modules():
        if not name or not isinstance(layer,torch.nn.Linear):
            continue
        lname=name.lower()
        p=LAYER_RE.search(lname)
        idx=int(p.group(1))if p else None
        if selected is not None and name not in selected:
            continue
        if allowed is not None and idx not in allowed:
            continue
        if not include_vision and any(x in lname.split(".") for x in ["vision","vision_model","visual"]):
            continue
        if selected is None:
            base=lname.removesuffix(".linear")
            last=base.split(".")[-1]
            attention=last in {"query","key","value","q_proj","k_proj","v_proj","o_proj","out_proj",
                            "qkv","qkv_proj","to_q","to_k","to_v","query_key_value","wq","wk","wv","wo"} or (
                            ("attn" in lname or "attention" in lname) and
                            last in {"proj","dense","gate_proj","relative_position_bias","c_attn"})
            output=last in {"o_proj","out_proj","down_proj","message_gate_proj","forget_gate_proj","fc2","wo","w2",
                            "c_proj"}or base.endswith(("output.dense","ffn.out","mlp.proj","o_proj.gate_proj"))
            if (role=="attention" and not attention) or (role=="output" and not output):
                continue
        if layer.weight.is_meta or not layer.weight.is_floating_point():
            continue
        exclusive_weight(model,layer.weight)
        result.append((name,layer,idx))
    if selected is not None and selected!={n for n,_,_ in result}:
        raise ValueError("Some named projections are missing, filtered or incompatible")
    return result
