"""Capture final-layer inputs from a local causal language model. No Hub access."""
from pathlib import Path
import argparse, os
from workshop_core.common import load, json_new, require, as_int


def record(model,rows,tokenizer=None):
    import torch
    head=model.get_output_embeddings()
    require(isinstance(head,torch.nn.Linear),"Expected a linear output head")
    calls=[]
    def capture(_,args):
        calls.append(args[0][0,-1].detach().to(device="cpu",dtype=torch.float32).clone())
    handle=head.register_forward_pre_hook(capture)
    saved=[]
    seen=set()
    model.eval()
    try:
        with torch.no_grad():
            for example in rows:
                name=example["id"]
                require(isinstance(name,str) and name and name not in seen,"Use distinct string IDs")
                seen.add(name)
                if "ids" in example:
                    tokens=[as_int(t,"input token",maximum=model.get_input_embeddings().weight.size(0)-1)
                            for t in example["ids"]]
                else:
                    require(tokenizer is not None and type(example.get("text")) is str,"Supply input IDs or text")
                    tokens=tokenizer(example["text"],add_special_tokens=True)["input_ids"]
                require(0<len(tokens)<=4096,"Use between 1 and 4096 input tokens per case")
                calls.clear()
                result=model(input_ids=torch.tensor([tokens]),use_cache=False)
                require(len(calls)==1,"The model did not call a single supported linear head")
                logits=result.logits[0,-1].cpu().float()
                replay=torch.nn.functional.linear(calls[0].to(head.weight),head.weight,head.bias).float()
                require(torch.isfinite(logits).all() and torch.allclose(logits,replay,rtol=1e-4,atol=2e-4)
                        and int(logits.argmax())==int(replay.argmax()),"The model transforms its logits after the head")
                item=dict(id=name,input=calls[0].tolist(),baseline_top=int(logits.argmax()))
                for k in ("accept","chosen","vote","previous","teacher","belief"):
                    if k in example:item[k]=example[k]
                saved.append(item)
    finally:
        handle.remove()
    require(saved,"Empty input panel")
    return dict(cases=saved)


def main(args):
    p=argparse.ArgumentParser(prog="workshop capture",description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("cases",type=Path)
    p.add_argument("output",type=Path)
    opt=p.parse_args(args)
    require(opt.folder.is_dir() and not opt.output.exists(),"Provide a local model and a new panel file")
    os.environ.update(HF_HUB_OFFLINE="1",HF_HUB_DISABLE_TELEMETRY="1")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    items=load(opt.cases)["cases"]
    model=AutoModelForCausalLM.from_pretrained(str(opt.folder.resolve()),local_files_only=True,
            use_safetensors=True,trust_remote_code=False,dtype=torch.float32)
    tokenizer=AutoTokenizer.from_pretrained(str(opt.folder.resolve()),local_files_only=True,
            trust_remote_code=False) if any("ids" not in item for item in items) else None
    panel=record(model,items,tokenizer)
    json_new(opt.output,panel)
    head=model.get_output_embeddings()
    names=[k+".weight" for k,v in model.named_modules() if v is head]
    print("Recorded",len(items),"rows for",names,"in",opt.output)
    if model.get_input_embeddings().weight is head.weight:
        print("Tied embedding detected. Re-evaluate the entire model after every change.")

