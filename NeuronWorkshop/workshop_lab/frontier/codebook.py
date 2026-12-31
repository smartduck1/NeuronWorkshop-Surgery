"""Validate a routing codebook, reassign symbols and extract masked encoder summaries."""
from __future__ import annotations
from torch.nn import functional as F

def validate(spec, *, maximum=2048):
    cls = spec['classes']
    prompts = spec['prefixes']
    if not isinstance(prompts, list) or not prompts or (not all((isinstance(p, str) for p in prompts))):
        raise ValueError('A list of instruction prefixes is required')
    if not isinstance(cls, list) or len(cls)<2:
        raise ValueError('Provide two or more classes')
    seen = set()
    names = []
    for c in cls:
        if not isinstance(c['name'], str) or not c['name'].strip() or c['name'] in names:
            raise ValueError('Use unique, nonempty class names')
        names.append(c['name'])
        if not isinstance(c['examples'], list) or len(c['examples']) < 2:
            raise ValueError('Use at least two examples per class')
        for t in c['examples']:
            if not isinstance(t, str) or not t.strip() or t.casefold().strip() in seen:
                raise ValueError('Examples must be distinct')
            seen.add(t.casefold().strip())
    if maximum is not None and len(seen)*len(prompts)>maximum:raise ValueError('Expanded examples exceed the selected budget')
    return names

def code_order(codes, n, *, alphabet=None):
    if type(n)is not int or n<=0:raise ValueError('Choose a positive class count')
    expected=list(alphabet)if alphabet is not None else [str(i+1)for i in range(n)]
    if len(expected)!=n or len(set(expected))!=n:raise ValueError('Choose one distinct code per label')
    if codes is None:
        codes = expected
    codes=list(codes)
    if len(codes)!=n or set(codes)!=set(expected):raise ValueError('Use a permutation of the codebook')
    return [codes.index(k) for k in expected]

def encode(model, tok, texts,*,maximum=512,device=None,encoder=None):
    import torch
    batch = tok(texts, return_tensors='pt', padding=True)
    if maximum is not None and batch["input_ids"].size(1)>maximum:raise ValueError("Token budget exceeded")
    if encoder is None:
        encoder=model.get_encoder()if hasattr(model,"get_encoder")else getattr(model,"encoder",model)
    if device is None:device=next(encoder.parameters(),torch.empty(0)).device
    batch={k:t.to(device)for k,t in batch.items()}
    valid=batch["attention_mask"]
    if valid.ndim!=2 or not (valid.sum(1)>0).all():raise ValueError("No valid tokens")
    states=encoder(**batch)
    hidden=states.last_hidden_state if hasattr(states,"last_hidden_state")else states[0]
    m=valid.unsqueeze(-1).to(hidden)
    if hidden.shape[:2]!=m.shape[:2]:raise ValueError("Incompatible encoder states")
    return states,valid,F.normalize((hidden*m).sum(1)/m.sum(1),dim=1)

__all__ = ['validate', 'code_order', 'encode']
