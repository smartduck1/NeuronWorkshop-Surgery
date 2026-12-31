"""Measure the incremental path on a newly initialized, offline decoder.

Run from the source folder with Python and the Transformers extras installed.
This verifies cache handling and measures local timing only. No claim about
language ability can be drawn from randomly initialized weights.
"""
from pathlib import Path
import argparse
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from workshop_core.common import json_new,digest,pretty
from workshop_core.prefix import transformer


def main():
    import torch
    import transformers as tr
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    torch.manual_seed(27821)
    torch.set_num_threads(2)
    tokens=["[PAD]","[UNK]","[EOS]","work","workshop","opens","today"]+[f"w{j}"for j in range(1024)]
    t=Tokenizer(WordLevel({s:i for i,s in enumerate(tokens)},unk_token=tokens[1]))
    t.pre_tokenizer=Whitespace()
    tok=tr.PreTrainedTokenizerFast(tokenizer_object=t,unk_token=tokens[1],pad_token=tokens[0],eos_token=tokens[2])
    config=dict(vocab_size=len(tokens),n_layer=4,n_head=4,n_embd=128,n_positions=768,
                bos_token_id=2,eos_token_id=2,pad_token_id=0)
    network=tr.GPT2LMHeadModel(tr.GPT2Config(**config)).eval()
    samples=[]
    for length in [64,256,512]:
        for shift in [0,37]:
            words=" ".join(f"w{(j*13+shift)%1024}"for j in range(length))
            samples.append(dict(id=f"length-{length}-{shift}",draft=words+" work",
                                final=words+" workshop opens today"))
    versions=dict(torch=str(torch.__version__),transformers=tr.__version__)
    info=transformer(network,tok,samples,identity=digest([27821,config,versions,tokens]),
                     repeats=7,warmup=2,max_tokens=6)
    json_new(args.output,dict(info,seed=27821,config=config,versions=versions))
    print(pretty({k:v for k,v in info.items()if k!="measurements"}))
    if not info["verified"]:raise SystemExit(2)


if __name__=="__main__":main()
