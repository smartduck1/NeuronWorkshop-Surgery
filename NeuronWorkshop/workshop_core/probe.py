"""Preview one or more unlabelled inputs. Never use these observations as test approval."""
from __future__ import annotations

from .common import as_int,canonical,keys,loads,require
from .evaluation import _request,_rows,cascade
from .history import Project
from .resident import Resident,checkout
from .runners import Sequential


def _first(a,b):
    for i,(x,y)in enumerate(zip(a,b)):
        if x!=y:return i
    return min(len(a),len(b)) if len(a)!=len(b) else None


def preview(project,revision,inputs,runner,*,against="base",scratch=None,cache_bytes=256<<20):
    """Compare ungraded runtime outputs under both batch orders.

    Dense tensor models use immutable cached views. Other engines receive a
    scratch materialization of each branch. Temporary materializations are
    checked for modification and removed after use. Incomplete or inconsistent
    answers remain visible. A preview can never authorize a graded bake.
    """
    spec=loads(canonical(inputs))
    keys(spec,["inputs"],["batch_size","repeats"])
    xs=spec["inputs"]
    require(type(xs)is list and xs,"Supply an inputs array")
    width=as_int(spec.get("batch_size",1),"batch size",1,len(xs))
    reps=as_int(spec.get("repeats",2),"preview repeats",1,128)
    cases=[dict(id=str(i),input=v)for i,v in enumerate(xs)]
    panel=dict(context="isolated",cases=cases)
    project.ledger.path(revision)
    project.ledger.path(against)
    resident=Resident(project,cache_bytes=cache_bytes)if isinstance(project,Project)and isinstance(runner,Sequential)else None
    ident=runner.identity
    def collect(fn):
        observations=[]
        for i in range(reps):
            req=_request(panel,width,i)
            raw=loads(canonical(fn(loads(canonical(req)))))
            clean=_rows(panel,ident,width,i,raw,graded=False)
            require(ident==runner.identity,"The runtime changed mid-preview")
            observations.append((clean,{r["id"]:r for r in raw["rows"]}))
        return observations
    def one(ref):
        if resident:
            return collect(lambda request:runner.from_weights(resident.view(ref),request))
        with checkout(project,ref,scratch=scratch)as path:
            return collect(lambda request:runner(path,request))
    a=one(against)
    b=one(revision) if revision!=against else a
    def output(rows):
        return [dict(answer=r["answer"],stop=r["stop"])for r in rows]
    results=[]
    for case in cases:
        key=case["id"]
        x,y=[obs[0][0][key]for obs in (a,b)]
        left,right=([block[1][key]for block in side]for side in (a,b))
        require(x["prompt_ids"]==y["prompt_ids"],"The two tokenized prompts differ")
        tokens=all("tokens"in v for v in left+right)
        def units(r):return r["tokens"]if tokens else canonical(r["answer"]).decode("ascii")
        first=_first(units(left[0]),units(right[0]))
        def stable(group):
            return all((v["stop"],v["answer"],units(v))==(group[0]["stop"],group[0]["answer"],units(group[0]))
                       for v in group)
        row=dict(id=key,before=output(left),after=output(right),
                 repeated_same=stable(left)and stable(right)if reps>1 else None,
                 complete=all(v["stop"]=="stop"for v in left+right),
                 unit="token"if tokens else"JSON character",first=first,
                 different=canonical(left[0]["answer"])!=canonical(right[0]["answer"]),
                 layers=cascade(x,y))
        if first is not None and tokens:
            def detail(rec):
                return {k:rec[k][first]for k in ("tokens","pieces","scores")if first<len(rec.get(k,()))}
            row["fork"]=[detail(left[0]),detail(right[0])]
        results.append(row)
    project.verify_base()
    return dict(type="workshop.preview.v1",graded=False,against=against,revision=revision,
                runtime=ident,repeats=reps,batch_size=width,rows=results,
                cache=resident.stats()if resident else None)
