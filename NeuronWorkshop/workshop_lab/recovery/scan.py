"""Compare frozen independent rechecks against earlier measurements."""
from .frontier import variants
from .search import rank


def design(data,*,count=10,seed=10,**options):
    rows=rank(data,**options)
    elite=[r["name"]for r in rows[:3]]
    return [m for m in variants(elite,limit=count+len(data),seed=seed) if m not in data][:count]


def inspect(first,second,**options):
    if first.keys()!=second.keys():raise ValueError("Unmatched configuration panel")
    a,b=rank(first,**options),rank(second,**options)
    changed={}
    for name in first:
        if first[name].keys()!=second[name].keys():raise ValueError("Unmatched case")
        changed[name]=sorted(k for k,v in first[name].items()if v!=second[name][k])
    return dict(first=a,second=b,changed=changed,stable=not any(changed.values()))

__all__=["design","inspect"]
