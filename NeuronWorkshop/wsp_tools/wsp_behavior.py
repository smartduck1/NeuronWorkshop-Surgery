"""Compare complete free-running outputs separately from teacher-forced head measurements."""
from __future__ import annotations
from workshop_core.common import as_int
from workshop_core.text_model import greedy,read_head
from workshop_lab.frontier.behavior import accepted,brief,classify_transition,norm_text,routed,score

__all__=["accepted","brief","classify_transition","control_set","features","generate",
         "norm_text","routed","score"]


def control_set(prompts,examples,*,labels,prefix="Give the class name. "):
    """Mix prior control prompts with new matched observations under a second instruction."""
    return list(prompts)+routed(examples,[prefix],codes=labels)


def generate(model,tok,qs,*,max_tokens=64,batch_size=16,records=False):
    """Run a causal or sequence-to-sequence model. Incomplete strings are explicitly marked."""
    request=dict(items=[dict(input=q,id=str(i)) for i,q in enumerate(qs)],
                 batch_size=as_int(batch_size,"batch size",1))
    rows=greedy(model,tok,request,max_tokens=max_tokens)["rows"]
    if records:return rows
    return [r["answer"]+(""if r["stop"]=="stop"else " [truncated]") for r in rows]


def features(model,tok,prompts,codes,**settings):
    """Observe first-decision and teacher-conditioned logits. Use only on fitting data."""
    return read_head(model,tok,prompts,codes,**settings)
