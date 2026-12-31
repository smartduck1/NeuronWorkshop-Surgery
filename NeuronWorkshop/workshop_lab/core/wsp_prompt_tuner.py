"""Estimate token counts or measure them using the supplied tokenizer."""
from __future__ import annotations
def est_tokens(text: str) -> int:
    return max(1, int(round(len(text) / 3.8))) if text else 0

def audit_prompt_text(name,text,*,encode=None,limit=None,reserve=0):
    """Count repeated lines and context pressure, using an actual tokenizer when supplied."""
    if not isinstance(text,str) or type(reserve)is not int or reserve<0 or (limit is not None and (type(limit)is not int or limit<=reserve)):
        raise ValueError("Invalid prompt or context budget")
    from collections import Counter
    tokens=len(encode(text)) if encode else est_tokens(text)
    lines=Counter(' '.join(line.split()).casefold() for line in text.splitlines()if line.strip())
    room=limit-tokens-reserve if limit else None
    return dict(name=name,tokens=tokens,estimated=encode is None,duplicate_lines=sum(n-1 for n in lines.values()),
                available=room,fits=None if room is None else room>=0)

__all__=['est_tokens','audit_prompt_text']
