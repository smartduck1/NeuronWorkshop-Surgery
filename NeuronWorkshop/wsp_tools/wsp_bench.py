"""Generate portable math, code, planning and memory panels with explicit reference answers.

Use challenge(seed=..., split="validation") for search and save a different
split for confirmation. No model, tokenizer or device is built into the bank.
The packaged questions are exercises, not a claim of benchmark performance.
"""
from __future__ import annotations
import math
import random

from workshop_core.common import as_int,digest,name_ok,require
from workshop_core.evaluation import panel_spec
from .code_checks import tasks


def code_panel(seed,split):
    """Disjoint function prompts and hidden checks for each split, using a restricted interpreter."""
    require(split in ("train","validation","test"),"Unknown split")
    items=list(tasks(seed=seed,suite="challenge"if split=="test"else"core").values())
    if split!="test":items=items[::2]if split=="train"else items[1::2]
    rows=[]
    for item in items:
        # Repeated draws of short lists can be identical. Keep one copy per argument set.
        values={}
        for args,answer in item["examples"]:
            key=digest(args)
            if key in values:
                require(values[key][1]==answer,"Contradictory programming examples")
            values[key]=[args,answer]
        rows.append(dict(id=item["id"],group="code",input=item["prompt"],
                         grade="function",accept=[list(values.values())]))
    return rows


def reasoning_cases(rng,*,size=6,difficulty=2):
    """Construct independently answerable arithmetic, ordering and sequence tasks."""
    as_int(size,"examples per group",1,512)
    level=as_int(difficulty,"difficulty",1,8)
    cases=[]
    def add(group,idx,text,answer,grade="numeric"):
        cases.append(dict(id=f"{group}-{idx}",group=group,input=text,grade=grade,accept=[answer]))
    def token():return "".join(rng.choices("ABCDEFGHJKLMNPQRSTUVWXYZ",k=5))
    for i in range(size):
        a,b,c,d,e=rng.sample(range(2,15+10*level),5)
        add("arithmetic",i,f"Return only the integer value of (({a} - {b}) * {c} + {d}) * {e}.",
            ((a-b)*c+d)*e)
        seq=rng.choices(range(-9*level,10*level),k=4+3*level)
        add("counting",i,f"How many adjacent pairs increase strictly in {seq}? Return only an integer.",
            sum(a<b for a,b in zip(seq,seq[1:])))
        tickets=rng.sample(range(100,1000),3+level)
        rhs=rng.sample(range(1,1000),len(tickets))
        fastest=min(range(len(tickets)),key=lambda j:rhs[j])
        description=", ".join(f"job {n} takes {t} seconds"for n,t in zip(tickets,rhs))
        add("planning",i,f"All jobs start together. {description}. Return only the ID of the first job to finish.",
            tickets[fastest])
        start=rng.randrange(23*60)
        durations=rng.choices(range(10,220),k=3+level)
        add("time",i,f"Start at {start//60:02}:{start%60:02}. Run jobs of {durations} minutes in sequence. "
            "Return the final minute of day as an integer from 0 through 1439.",(start+sum(durations))%1440)
        ring=rng.randrange(7,81)
        initial=rng.randrange(ring)
        steps=rng.choices(range(-2*ring,2*ring+1),k=4+level)
        add("state",i,f"Positions on a ring run from 0 to {ring-1}. Start at {initial}. "
            f"Add {steps} one by one, wrapping both ways. Return only the final position.",
            (initial+sum(steps))%ring)
        keys=set()
        while len(keys)<6*level:keys.add(token())
        codes={k:token()for k in sorted(keys)}
        order=list(codes.items())
        rng.shuffle(order)
        key=rng.choice(order)[0]
        text=" ".join(k+"="+v for k,v in order)
        add("memory",i,f"Read this table. {text}. Return only the code for {key}.",codes[key],"text")
        nodes=rng.sample(range(1000,9999),level+3)
        transitions=list(zip(nodes,nodes[1:]))
        rng.shuffle(transitions)
        lines=", ".join(f"{a} before {b}"for a,b in transitions)
        position=rng.randint(2,len(nodes)-1)
        add("ordering",i,f"The list has these ordering constraints. {lines}. "
            f"Which ID is at one-based position {position}? Return only the ID.",nodes[position-1])
    return cases


def challenge(*,seed=8741,split="validation",size=6,difficulty=2,repeats=3,batches=(1,4),
              groups=None,min_gains=1):
    """Build a reproducible panel. Use independent seeds and reserve the test split."""
    as_int(seed,"seed",0,2**53-1)
    require(split in ("train","validation","test"),"Unknown split")
    stream=int(digest(["workshop.challenge.v1",split,seed])[:16],16)
    rng=random.Random(stream)
    rows=reasoning_cases(rng,size=size,difficulty=difficulty)+code_panel(stream,split)
    if groups is not None:
        selected=set(groups)
        require(selected and selected<={x["group"]for x in rows},"Unknown task group")
        rows=[r for r in rows if r["group"]in selected]
    return panel_spec(dict(name=f"Challenge {seed}, {split}, level {difficulty}",split=split,cases=rows,
                      batches=list(batches),repeats=repeats,min_gains=min_gains))


def run_benchmark(project,revision,runner,*,panel=None,**settings):
    """Grade every ancestor on a caller panel or on the generated suite."""
    from workshop_core.evaluation import evaluate
    require(not (panel is not None and settings),"Pass a panel or generator settings")
    return evaluate(project,revision,panel if panel is not None else challenge(**settings),runner)
