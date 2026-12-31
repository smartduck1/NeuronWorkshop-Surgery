"""Search the local boundary around measured edits and quantify non-additive effects."""
from __future__ import annotations
from itertools import combinations
from .search import coordinates,rank
from .rescue import mutations


def neighbours(name):
    coords=coordinates(name)
    return [name[:i]+str(1-v)+name[i+1:] for i,v in enumerate(coords)]


def parents(name):
    return [x for x in neighbours(name) if x.count("1")<name.count("1")]


def variants(anchors,*,limit=256,seed=8):
    """Generate a balanced round-robin sample of near and second-order variations."""
    anchors=sorted(set(anchors))
    if not anchors or len(set(map(len,anchors)))!=1:raise ValueError("Expected aligned masks")
    pools=[mutations(a,anchors,limit=limit,seed=seed+j) for j,a in enumerate(anchors)]
    out=[]
    used=set(anchors)
    for i in range(max(map(len,pools))):
        for options in pools:
            if i<len(options)and options[i]not in used:
                used.add(options[i])
                out.append(options[i])
                if len(out)>=limit:return out
    return out


def compare(reference,alternative):
    if not reference or set(reference)!=set(alternative):raise ValueError("Unmatched conditions")
    return dict(gained=sorted(k for k in reference if not reference[k] and alternative[k]),
                lost=sorted(k for k in reference if reference[k] and not alternative[k]))


def interactions(records,anchor,*,max_pairs=50000):
    """Use only complete 2x2 contrasts and expose unmeasured corners."""
    if anchor not in records:raise ValueError("Measure the anchor first")
    rank(records)
    n=len(anchor)
    if n*(n-1)//2>max_pairs:raise ValueError("Split this experiment into smaller groups")
    sides=neighbours(anchor)
    pairs=[]
    missing=set()
    for i,j in combinations(range(n),2):
        a,b=sides[i],sides[j]
        both=a[:j]+b[j]+a[j+1:]
        if not {a,b,both}<=records.keys():
            missing.update({a,b,both}-records.keys())
            continue
        delta={k:int(records[both][k])-int(records[a][k])-int(records[b][k])+int(v)
               for k,v in records[anchor].items()}
        pairs.append(dict(axes=[i,j],joint=both,net=sum(delta.values()),
                          cases={k:v for k,v in delta.items()if v},
                          **compare(records[anchor],records[both])))
    return dict(pairs=pairs,missing=sorted(missing))


def frontier(data,**guards):
    """Return the non-dominated measured configurations by gains, losses, size and missing goals."""
    rows=rank(data,**guards)
    def costs(r):return (-r["score"],len(r["lost"]),len(r["missing"]),r["swaps"])
    def dominates(a,b):
        x,y=costs(a),costs(b)
        return x!=y and all(i<=j for i,j in zip(x,y))
    return [q for q in rows if not any(dominates(p,q)for p in rows)]

__all__=["neighbours","parents","variants","compare","interactions","frontier"]
