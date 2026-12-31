"""Sample one- and two-switch changes, including on very wide masks."""
import itertools
import random
from .search import coordinates


def mutations(name,excluded=(),limit=490,*,seed=128734):
    n=len(coordinates(name))
    if type(limit)is not int or limit<1:raise ValueError("Invalid mutation budget")
    rng=random.Random(seed)
    blocked=set(excluded)|{name}
    result=[]
    for size in (1,2):
        if n<size:break
        if n<=128:
            choices=list(itertools.combinations(range(n),size))
            rng.shuffle(choices)
        else:
            choices=(rng.sample(range(n),size)for _ in range(5*limit))
        for group in choices:
            b=list(name)
            for i in group:b[i]="0"if b[i]=="1"else"1"
            key="".join(b)
            if key not in blocked:
                result.append(key)
                blocked.add(key)
            if len(result)==limit:return result
    return result

__all__=["mutations"]
