"""Generate hard evaluation panels without a fixed model, service or GPU.

The stress suite adds dependency schedules, per-element checks, decoy-heavy
retrieval and multi-step arithmetic to the general challenge generator.
Scores depend on length and formatting. Inspect results per group and treat
truncated generations as ungraded. Use the prefix probe for cache timing.
"""
from __future__ import annotations
import random
import json
import heapq
from workshop_core.common import as_int,digest,require
from workshop_core.evaluation import panel_spec,evaluate
from .wsp_count_plan_bench import rows
from .wsp_bench import challenge


def shortest_paths(edges,start,nodes):
    """Compute nonnegative directed distances for generation of planning checks."""
    distances={start:0}
    queue=[(0,start)]
    while queue:
        cost,node=heapq.heappop(queue)
        if distances[node]!=cost:continue
        for left,right,value in edges:
            if left!=node:continue
            as_int(value,"edge cost")
            new=cost+value
            if right not in distances or new<distances[right]:
                distances[right]=new
                heapq.heappush(queue,(new,right))
    require(all(k in distances for k in nodes),"All requested destinations must be reachable")
    return [distances[k]for k in nodes]


def _extras(rng,size,difficulty):
    cases=rows(rng,size=size,difficulty=difficulty)
    for i in range(size):
        def add(label,text,answer,grade="numeric"):
            cases.append(dict(id=f"{label}-{i}",group=label,input=text,accept=[answer],grade=grade))
        tags=rng.sample(range(101,999),difficulty+6)
        links=list(zip(tags,tags[1:]))
        pool=[(a,b)for a in tags for b in tags if a!=b and (a,b)not in links]
        links.extend(rng.sample(pool,len(tags)+difficulty))
        edges=[[a,b,rng.randrange(1,60)]for a,b in links]
        rng.shuffle(edges)
        targets=rng.sample(tags[1:],k=2+difficulty//2)
        add("routes",f"Each [a,b,c] is a directed path from a to b of cost c. {json.dumps(edges)}. "
            f"Starting at {tags[0]}, return the minimum cost to each destination in order {targets} as one JSON integer array.",
            shortest_paths(edges,tags[0],targets),"items")
        data=rng.sample(range(100000,900000),2+3*difficulty)
        seed=data[0]
        divisor=rng.choice([73,83,97,103])
        factor=rng.randrange(2,6)
        result=seed
        for entry in data[1:]:
            result=(result*factor+entry)%divisor
        add("recurrence",f"Begin with s = {seed}. For each v in {data[1:]}, set s to the remainder "
            f"of ({factor} * s + v) divided by {divisor}. Return only the final integer.",result)
        values=rng.sample(range(10**6,10**7),100*difficulty)
        records=rng.sample(range(100000,900000),len(values))
        a=rng.randrange(0,len(values)//3)
        b=rng.randrange(len(values)//3,2*len(values)//3)
        c=rng.randrange(2*len(values)//3,len(values))
        order=rng.sample([a,b,c],3)
        text=" ".join(f"{k}={v}"for k,v in zip(records,values))
        add("retrieval",f"Here are unique numeric keys and their current values. {text}. "
            f"Read the values for keys {[records[j]for j in order]} in order. Return only a JSON array of three integers.",
            [values[j]for j in order],"items")
    return cases


def stress(*,seed=8741,split="validation",size=6,difficulty=2,repeats=3,batches=(1,4),
           groups=None,min_gains=1):
    """Build a strict reproducible stress panel with per-item regression detection."""
    result=challenge(seed=seed,split=split,size=size,difficulty=difficulty,repeats=repeats,
                     batches=(1,),min_gains=min_gains)
    result["name"]=f"Stress {seed}, {split}, level {difficulty}"
    result["batches"]=list(batches)
    rng=random.Random(digest(["stress.v2",seed,split]))
    result["cases"].extend(_extras(rng,size,difficulty))
    if groups is not None:
        wanted=set(groups)
        require(wanted and wanted<={c["group"]for c in result["cases"]},"Unknown stress group")
        result["cases"]=[c for c in result["cases"]if c["group"]in wanted]
    return panel_spec(result)


def run_benchmark(project,revision,runner,**settings):
    """Recheck the entire branch with the caller's runtime."""
    return evaluate(project,revision,stress(**settings),runner)
