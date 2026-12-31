"""Explain measured switch experiments on a validation split.

Use effects() on a scalar outcome table or Campaign.diagnose() on verified
experiments. Exact Shapley allocations require every switch combination.
Incomplete studies report directly observed contrasts and never impute a score.
"""
from __future__ import annotations
from itertools import combinations
import math

from wsp_tools.wsp_chaintrace import compare
from .common import as_int,require,name_ok,number,inside,load,digest
from .evaluation import _rows,cascade,check_evidence


def _differences(samples, width, order, complete):
    """Use uniform context size and uniform coalitions of each size."""
    if not samples:
        return dict(observed=0,mean=None,allocation=None)
    mean=math.fsum(t[1]for t in samples)/len(samples)
    value=None
    if complete:
        value=math.fsum(v/math.comb(width-order,c.bit_count()) for c,v in samples)/(width-order+1)
    return dict(observed=len(samples),mean=mean,allocation=value)


def _mask(word,n):
    return format(word,f"0{n}b")


def effects(labels,levels,*,limit=20,pairs=True,max_pair_work=2_000_000):
    """Estimate a group contribution using matched on and off outcomes.

    labels sets left-to-right bit order. levels maps masks such as "011" to a
    scalar where larger is better. Positive pair curvature is complementarity
    in the measured score. Coverage counts refer to different contexts, never
    repeat runs. Correlated groups, order of edits and a narrow validation set
    can all affect interpretation. A group effect does not isolate a neuron.
    """
    n=len(labels)
    require(0<n<=4096 and len({name_ok(t)for t in labels})==n,"Use distinct group names")
    limit=as_int(limit,"display limit",1,500)
    as_int(max_pair_work,"pair budget",0)
    require(type(pairs)is bool and isinstance(levels,dict)and levels,"Supply measured mask outcomes")
    values={}
    for bits,v in levels.items():
        require(type(bits)is str and len(bits)==n and set(bits)<=set("01"),"Malformed switch mask")
        score=number(v)
        require(abs(score)<1e295,"Scale scores before calculating interactions")
        values[int(bits,2)]=score
    values=dict(sorted(values.items()))
    complete=len(values)==1<<n
    rows=[]
    masks=[1<<(n-1-i)for i in range(n)]
    require(len(values)*n<=32_000_000,"Choose a smaller group block")
    for i,bit in enumerate(masks):
        comparisons=[(key,values[key|bit]-base)for key,base in values.items()
                        if not key&bit and key|bit in values]
        positive=sum(d>0 for _,d in comparisons)
        negative=sum(d<0 for _,d in comparisons)
        def edge(k,d):
            return dict(off=_mask(k,n),on=_mask(k|bit,n),delta=d)
        extrema=[]
        if comparisons:
            best=max(comparisons,key=lambda item:item[1])
            worst=min(comparisons,key=lambda item:item[1])
            if best[1]>0:extrema.append(edge(*best))
            if worst[1]<0:extrema.append(edge(*worst))
        rows.append(dict(name=labels[i],index=i,helped=positive,hurt=negative,
                    reversal=bool(positive and negative),examples=extrema,
                    **_differences(comparisons,n,1,complete)))
    movement=values[(1<<n)-1]-values[0] if 0 in values and (1<<n)-1 in values else None
    if complete:
        total=math.fsum(r["allocation"]for r in rows)
        require(abs(total-movement)<=1e-10*max(1.,max(abs(v)for v in values.values())),
                "Failed to reconcile contributions with the measured score")
    interactions=[]
    reason=None
    if not pairs:
        reason="disabled"
    elif len(values)*n*(n-1)//2>max_pair_work:
        reason="pair budget"
    else:
        for i,j in combinations(range(n),2):
            a,b=masks[i],masks[j]
            block=a|b
            diffs=[]
            for state,x in values.items():
                if state&block or state|a not in values or state|b not in values or state|block not in values:
                    continue
                v=math.fsum([x,values[state|block],-values[state|a],-values[state|b]])
                diffs.append((state,v))
            if not diffs:continue
            key,peak=max(diffs,key=lambda t:abs(t[1]))
            if peak==0:continue
            interactions.append(dict(first=labels[i],second=labels[j],context=_mask(key,n),
                    peak=peak,**_differences(diffs,n,2,complete)))
        interactions.sort(key=lambda t:(-abs(t["allocation"]if complete else t["mean"]),-abs(t["peak"]),t["first"],t["second"]))
    return dict(complete=complete,measured=len(values),total=str(1<<n),change=movement,
                groups=rows,interactions=interactions[:limit],interaction_count=len(interactions),
                pairs_skipped=reason)


def _sample(trials,folder,mask,zero):
    if mask==zero:
        mask=next((m for m,r in trials.items()if r["usable"]),None)
        required=None
    else:
        required=mask
    require(mask in trials and trials[mask]["usable"],"Select a stable, measured trial")
    order=list(trials).index(mask)
    file=inside(folder,f"trials/{order:09d}/evidence.json")
    report=load(file,limit=512<<20)
    detail=trials[mask]
    require(report["id"]==detail["report"],"The evidence for this switch changed")
    payload,_=check_evidence(report)
    revision=detail["revision"] if required else payload["lineage"][-2]
    return payload,revision


def _trace(study,trials,case,left,right):
    """Observe first output and activation changes for every aligned repeat."""
    zero=study.zero
    # When one side is the control, use the other side's own matched baseline.
    if left==zero or right==zero:
        b,rb=_sample(trials,study.folder,right if left==zero else left,zero)
        a,ra=b,b["lineage"][-2]
        if right==zero:ra,rb=rb,ra
    else:
        a,ra=_sample(trials,study.folder,left,zero)
        b,rb=_sample(trials,study.folder,right,zero)
    panel=study.validation
    passes=[(w,i) for w in panel["batches"] for i in range(panel["repeats"])]
    result=[]
    for (w,i),x,y in zip(passes,a["runs"][ra],b["runs"][rb],strict=True):
        before=_rows(panel,a["runtime"],w,i,x)[case]
        after=_rows(panel,b["runtime"],w,i,y)[case]
        change=compare(before,after,details=False)
        activation=cascade(before,after)
        units="tokens" if "tokens" in next(t for t in x["rows"] if t["id"]==case) else "JSON bytes"
        result.append(dict(batch=w,repeat=i,unit=units,change=change,activations=activation,
                      before=before["ok"],after=after["ok"],
                      before_error=before.get("error"),after_error=after.get("error")))
    return dict(left=left,right=right,from_revision=ra,to_revision=rb,
                switches=[label for label,u,v in zip(study.labels,left,right)if u!=v],observations=result)


def _repairs(study,records,control,focus,case,part,limit):
    """Find measured candidates that retain all observed successes in the focus trial."""
    table=study._rank(records,control)
    baseline=control if focus==study.zero else records[focus]
    good=set(baseline["correct"])
    sub=set(map(tuple,baseline["subcases"]))
    margins={c["id"]:c.get("max_drift",0.)for c in study.validation["cases"]}
    choices=[]
    for row in table:
        m=row["mask"]
        if m==focus or not row["eligible"]:
            continue
        trial=records[m]
        if not good<=set(trial["correct"])or not sub<=set(map(tuple,trial["subcases"])):
            continue
        if part is None and case not in trial["correct"] or part is not None and [case,part]not in trial["subcases"]:
            continue
        if any(v is not None and (trial["errors"][k] is None or trial["errors"][k]>v+margins[k])
                    for k,v in baseline["errors"].items()):
            continue
        changed=[name for name,x,y in zip(study.labels,focus,m) if x!=y]
        choices.append(dict(mask=m,revision=row["revision"],distance=len(changed),switches=changed,
                        added=sorted(set(trial["correct"])-good),correct=len(trial["correct"])))
    choices.sort(key=lambda t:(t["distance"],-t["correct"],t["mask"]))
    return choices[:limit],len(choices)


def diagnose(study,case,*,focus=None,against=None,part=None,metric=False,limit=20):
    """Recheck the validation journal and explain an observed outcome without running a model.

    focus selects a measured bit mask. against selects a trace comparison.
    part selects an individual code or list check. metric selects negative
    worst error for a lower-is-better error measure. Suggestions are measured
    on validation only and do not grant permission to finalize a model.
    """
    from .campaign import _exclusive
    name_ok(case)
    selected=next((c for c in study.validation["cases"] if c["id"]==case),None)
    require(selected is not None and study.validation.get("split")=="validation","Choose a validation case ID")
    require(type(metric)is bool and not(metric and part is not None),"Choose one diagnostic scale")
    if part is not None:
        require(selected.get("grade")in ("function","items"),"Choose a case with multiple checks")
        as_int(part,"check number",0,len(selected["accept"][0])-1)
    with _exclusive(study.folder):
        records,control,head=study._read()
        used={k:r for k,r in records.items()if r["usable"]}
        require(used and control,"Collect a stable validation trial first")
        table={study.zero:control,**used}
        if focus is None:focus=next(reversed(used))
        if against is None:against=study.zero
        require(type(focus)is str and type(against)is str and focus in table and against in table
                   and focus!=against,"Choose different measured and stable masks")
        if metric:
            require(all(t["errors"].get(case)is not None for t in table.values()),"Choose a measured error metric")
            levels={m:-t["errors"][case]for m,t in table.items()}
        elif part is not None:
            levels={m:int([case,part]in t["subcases"])for m,t in table.items()}
        else:
            levels={m:int(case in t["correct"])for m,t in table.items()}
        trace=_trace(study,records,case,against,focus)
        report=effects(study.labels,levels,limit=limit)
        if not metric:
            from .credit import binary_bounds,priority
            bounds=binary_bounds(study.labels,levels)
            report["next_credit"]=priority(study.labels,[study.zero,*records],limit=min(5,limit))
            for item,interval in zip(report["groups"],bounds["groups"],strict=True):
                item["bounds"]=interval
        choices,count=_repairs(study,records,control,focus,case,part,limit)
        report.update(type="workshop.intervention.v1",split="validation",case=case,part=part,
                      score="negative worst error"if metric else "correct",focus=focus,against=against,
                      from_score=levels[against],to_score=levels[focus],ledger=head,
                      campaign=study.id,excluded=len(records)-len(used),values_id=digest(levels),
                      trace=trace,options=choices,option_count=count)
        return report
