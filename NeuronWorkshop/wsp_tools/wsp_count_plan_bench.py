"""Generate reproducible exact counting, batch transformations and multi-stage planning checks.

Use build() for a standalone panel. Each list entry has its own regression
check. Use workshop_core.prefix for the independent prefix timing test.
"""
from __future__ import annotations

import json
import random

from workshop_core.common import as_int,digest,require
from workshop_core.evaluation import panel_spec


def rows(rng,*,size=6,difficulty=2):
    """Return cases with computed references. The supplied random generator is advanced."""
    n=as_int(size,"number of each task",1,512)
    depth=as_int(difficulty,"difficulty",1,8)
    data=[]
    def add(group,i,text,expected):
        data.append(dict(id=f"{group}-{i}",group=group,input=text,
                         grade="items"if type(expected)is list else "numeric",accept=[expected]))
    for i in range(n):
        marker="".join(rng.choices("ACGT",k=3))
        chars="".join(rng.choices("ACGT",k=40+20*depth))
        start=rng.randrange(0,len(chars)-10)
        chars=chars[:start]+marker*3+chars[start+9:]
        count=sum(chars.startswith(marker,j)for j in range(len(chars)))
        add("overlap",i,f"Count every occurrence of {marker} in {chars}, including overlaps. Return one integer.",count)
        values=rng.choices(range(-80,81),k=10+depth)
        d=rng.randrange(2,10)
        a,b=rng.sample(range(2,13),2)
        add("transform",i,f"For each x in {json.dumps(values)}, output {a}*x when x is divisible by {d}, "
            f"otherwise x+{b}. Preserve order and return only a JSON array of integers.",
            [a*x if x%d==0 else x+b for x in values])
        inventory=rng.randint(2,90)
        receipts=rng.choices(range(1,27),k=6+depth)
        orders=rng.choices(range(2,29),k=len(receipts))
        text=f"Begin with {inventory} units. Each day receive {receipts} respectively, then fill demand {orders} respectively. "
        balances=[]
        for stock,demand in zip(receipts,orders):
            inventory=max(0,inventory+stock-demand)
            balances.append(inventory)
        add("balances",i,text+"Lose unfilled demand permanently. Return each end-of-day stock level as one JSON integer array.",balances)
        jobs=rng.sample(range(100,900),k=depth+4)
        lengths={v:rng.randint(1,25)for v in jobs}
        links={}
        finish={}
        for j,tag in enumerate(jobs):
            needs=sorted(rng.sample(jobs[:j],k=min(j,rng.randint(1,3))))
            links[str(tag)]=[lengths[tag],needs]
            finish[tag]=lengths[tag]+max((finish[t]for t in needs),default=0)
        order=rng.sample(jobs,k=len(jobs))
        display=json.dumps({str(j):links[str(j)]for j in order},separators=(",",":"))
        add("prerequisites",i,"Start at minute zero with unlimited workers. Each job starts immediately when all its prerequisites finish. "
            "Each entry gives a job ID mapped to [duration, prerequisite IDs]. "+display+
            f" Return earliest finish minutes in ID order {order} as one JSON integer array.",
            [finish[tag]for tag in order])
    return data


def build(*,seed=101,split="validation",difficulty=2,size=6,repeats=3,batches=(1,4)):
    """Generate a panel whose split and seed determine independent inputs."""
    require(split in ("train","validation","test"),"Unknown split")
    as_int(seed,"seed",0,2**53-1)
    rng=random.Random(digest(["count-plan.v1",seed,split]))
    return panel_spec(dict(split=split,cases=rows(rng,size=size,difficulty=difficulty),
                      repeats=repeats,batches=list(batches)))
