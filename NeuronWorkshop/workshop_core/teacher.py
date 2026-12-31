"""Outcome-checked teaching data and protected linear corrections.

Use only training data here. Training correctness is a diagnostic. The same
checkpoint still needs evaluation on genuinely new examples.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import tempfile

import numpy as np

from .partition import training_keys, fitting_keys, panel_keys
from .common import (as_int,canonical,digest,keys,loads,name_ok,number,pretty,publish_dir,
                     require,write_new)
from .edits import Inputs,edit_tensor,numeric
from .evaluation import _grade,_rows,observe,panel_spec
from .formats import open_model


def _training(panel):
    spec=panel_spec(panel)
    require(spec.get("split")=="train","Use an explicit training split, separate from later tests")
    require(len(training_keys(r["input"]for r in spec["cases"]))==len(spec["cases"]),
            "Repeated training input")
    return spec


def _select(spec,candidates,minimum):
    as_int(minimum,"minimum confirmations",2)
    lessons=[]
    pairs=[]
    review=[]
    by_case=defaultdict(lambda:defaultdict(list))
    for trial in candidates:
        by_case[trial["id"]][digest(trial["answer"])].append(trial)
    for row in spec["cases"]:
        key=row["id"]
        positive=[]
        negative=[]
        pending=0
        for trials in by_case[key].values():
            votes=len({t.get("restart",index)for index,t in enumerate(trials)})
            if votes<minimum or any(t["ok"]is None for t in trials):
                pending+=1
                continue
            require(len({t["ok"]for t in trials})==1,"Same answer has inconsistent grades")
            flags=trials[0]["checks"] or []
            example=dict(answer=trials[0]["answer"],observations=votes,
                         sources=sorted({t["source"]for t in trials}),
                         passed_parts=sum(v is True for v in flags))
            (positive if trials[0]["ok"] else negative).append(example)
        if not positive:
            review.append(dict(id=key,reason="no confirmed correct answer",pending=pending))
            continue
        # Keep every confirmed alternative. A correct rewrite is never a negative.
        positive.sort(key=lambda item:(-item["observations"],digest(item["answer"])))
        negative.sort(key=lambda item:(-item["passed_parts"],-item["observations"],digest(item["answer"])))
        best=positive[0]
        lessons.append(dict(id=key,input=row["input"],answer=best["answer"],
                            alternatives=positive,unchecked=pending))
        if negative:
            pairs.append(dict(id=key,input=row["input"],chosen=best["answer"],rejected=negative[0]["answer"],
                             support=best["observations"],negative_support=negative[0]["observations"]))
    return dict(type="workshop.teacher.v1",train=digest(spec),observations=len(candidates),
                minimum=minimum,lessons=lessons,pairs=pairs,review=review,
                exclude=panel_keys(spec))


def harvest(project,revisions,panel,runner,*,minimum=2,temp_dir=None):
    """Collect confirmed training answers and contrastive pairs across exact saved revisions."""
    spec=_training(panel)
    require(type(revisions)in (list,tuple) and revisions and len(set(revisions))==len(revisions),
            "Choose distinct teacher checkpoints")
    project.verify_base()
    samples=[]
    ident=runner.identity
    passes=[(b,i)for b in spec["batches"] for i in range(spec["repeats"])]
    for rev in revisions:
        project.ledger.path(rev)
        with tempfile.TemporaryDirectory(prefix="nw-teach-",dir=temp_dir)as tmp:
            fresh=project._materialize(rev,Path(tmp)/"model")
            snap=fresh.snapshot()
            runs=observe(fresh.path,runner,spec)
            if hasattr(project,"_check_materialized"):
                project._check_materialized(fresh,snap)
            else:
                require(open_model(fresh.path,trusted=project.trusted).snapshot()==snap,"Teacher changed model data")
            require(ident==runner.identity,"Teacher identity changed")
            for (width,i),raw in zip(passes,runs,strict=True):
                for k,r in _rows(spec,ident,width,i,raw).items():
                    samples.append(dict(id=k,answer=loads(r["answer"]),ok=r["ok"],
                                        checks=r.get("checks"),source=rev))
    project.verify_base()
    return dict(_select(spec,samples,minimum),base=project.base_id,runtime=ident,
                revisions=list(revisions),transcript=digest(samples))


def refine(panel,propose,*,rounds=2,attempts=2,minimum=2):
    """Ask a trusted callback for candidates with feedback from earlier rounds.

    propose(input, previous, round_index, attempt_index) returns
    {"answer": ..., "stop": "stop" | "length" | "unknown"}. previous contains
    only the agent's prior answers and pass counts. No solutions, hidden test
    values or answer keys are sent into the generator. Never run its code.
    """
    spec=_training(panel)
    as_int(rounds,"rounds",1,1024)
    as_int(attempts,"attempts",1,1024)
    samples=[]
    for row in spec["cases"]:
        previous=[]
        for i in range(rounds):
            results=[]
            for j in range(attempts):
                inp,prior=loads(canonical([row["input"],previous]))
                item=loads(canonical(propose(inp,prior,i,j)))
                keys(item,["answer","stop"])
                require(item["stop"]in ("stop","length","unknown"),"Invalid proposal stop reason")
                ans=item["answer"]
                if item["stop"]=="stop":
                    require(ans is not None,"A complete answer is required")
                    ok,checks=_grade(row,ans)
                else:
                    ok,checks=None,None
                samples.append(dict(id=row["id"],answer=ans,source=f"round-{i}",ok=ok,checks=checks,restart=j))
                results.append(dict(answer=ans,correct=ok,
                              passed_parts=None if checks is None else sum(v is True for v in checks)))
            previous=results
    return dict(_select(spec,samples,minimum),transcript=digest(samples))


def save_lessons(report,output):
    """Save plain JSON Lines for downstream supervised and preference training."""
    with publish_dir(output)as dest:
        for k in ("pairs","lessons","review"):
            write_new(dest/(k+".jsonl"),b"".join(canonical(row)+b"\n"for row in report[k]))
        summary={k:v for k,v in report.items()if k not in ("pairs","lessons","review")}
        summary.update(pairs=len(report["pairs"]),lessons=len(report["lessons"]),
                       review=len(report["review"]),id=digest(report))
        write_new(dest/"summary.json",pretty(summary))
    return summary


def _examples(data):
    x=numeric(data,np.float64)
    require(x.ndim==2,"Use [sample, feature] matrices")
    return x


def _accuracy(x,w,y,b):
    correct=[]
    gaps=[]
    for i,row in enumerate(x):
        score=w@row+b
        require(np.isfinite(score).all(),"Nonfinite score")
        correct.append(int(np.argmax(score))==y[i])
        truth=score[y[i]]
        score[y[i]]=-np.inf
        gaps.append(float(truth-score.max()))
    return np.array(correct),gaps


def head_correction(weight,features,classes,*,bias=None,anchors=None,margin=.25,
                    passes=40,step=1.,seed=773,rank_tolerance=None):
    """Cycle through violated multiclass half-spaces in unprotected directions.

    A local correction changes the correct and strongest competing row. The
    update is perpendicular to the protected input span. Biases stay frozen.
    Conflicting constraints can be infeasible. Inspect blocked rows and use
    the held-out gate after storage conversion.
    """
    x,w=_examples(features),_examples(weight)
    y=np.asarray(classes)
    require(y.ndim==1 and len(x)==len(y) and y.dtype.kind in "iu" and
            np.all((y>=0)&(y<len(w))) and len(w)>=2 and x.shape[1]==w.shape[1],
            "Features, labels and readout widths disagree")
    b=np.zeros(len(w))if bias is None else numeric(bias,np.float64)
    require(b.shape==(len(w),),"Wrong bias width")
    require(number(margin)>0 and 0<number(step)<=1,"Use a positive margin and 0 < step <= 1")
    as_int(passes,"passes",1)
    as_int(seed,"seed",0)
    if rank_tolerance is not None:
        require(0<=number(rank_tolerance)<1,"Bad relative rank tolerance")
    free=x.copy()
    rank=0
    if anchors is not None:
        p=_examples(anchors)
        require(p.shape[1]==x.shape[1],"Wrong protected width")
        _,s,v=np.linalg.svd(p,full_matrices=False)
        cut=np.finfo(float).eps*max(p.shape) if rank_tolerance is None else rank_tolerance
        rank=int((s>s.max()*cut).sum())
        basis=v[:rank]
        free-=(x@basis.T)@basis
        free-=(free@basis.T)@basis
    denominators=np.sum(free*x,axis=1)
    tolerances=np.finfo(float).eps*np.sum(x*x,axis=1)*max(x.shape[1],8)
    initial,_=_accuracy(x,w,y,b)
    rng=np.random.default_rng(seed)
    work=w.copy()
    best=w.copy()
    best_score=None
    blocked=set()
    records=[]
    for turn in range(passes):
        updated=0
        for j in rng.permutation(len(x)):
            k=y[j]
            scores=work@x[j]+b
            require(np.isfinite(scores).all(),"Overflow while fitting a readout")
            truth=scores[k]
            scores[k]=-np.inf
            z=int(scores.argmax())
            gap=margin-(truth-scores[z])
            if gap<=1.e-12*margin:continue
            if denominators[j]<=tolerances[j]:
                blocked.add(int(j))
                continue
            change=(step*gap/(2*denominators[j]))*free[j]
            work[k]+=change
            work[z]-=change
            updated+=1
        good,gaps=_accuracy(x,work,y,b)
        losses=int(np.sum(initial&~good))
        target=(losses,-int(good.sum()),sum(max(0.,margin-g)for g in gaps))
        records.append(dict(pass_number=turn+1,updates=updated,correct=int(good.sum()),lost=losses))
        if best_score is None or target<best_score:
            best_score=target
            best=work.copy()
        if not updated:break
    return best,dict(samples=len(x),guard_rank=rank,blocked=sorted(blocked),passes=records,
                     before=int(initial.sum()),best=-best_score[1],lost=best_score[0])


def stage_readout(project,target,features,classes,*,parent="base",transpose=False,
                  bias=None,anchors=None,max_drift=1.e-5,limits=None,label="Protected readout",source_inputs=None,**options):
    """Teach a real stored matrix. Require a measured training gain and retained earlier training answers."""
    require(type(transpose)is bool and number(max_drift)>=0,"Bad orientation or drift budget")
    slot=project.model.slot(target)
    raw=project.overlay(parent).resolve(target)
    base=slot.decode(raw)
    x=_examples(features)
    y=np.asarray(classes)
    w=base.T if transpose else base
    b=0. if bias is None else project.read(bias,parent)
    new,info=head_correction(w,x,y,bias=None if bias is None else b,anchors=anchors,**options)
    op=dict(op="set",target=name_ok(target),value=new.T if transpose else new)
    limits=limits if limits is not None else {"collateral":0}
    packed,metrics=edit_tensor(slot,raw,[op],Inputs(Path.cwd()),limits)
    actual=slot.decode(packed)
    if transpose:
        actual=actual.T
    drift=0.
    if anchors is not None:
        drift=float(np.abs(_examples(anchors)@(actual.astype(float)-w).T).max())
        require(drift<=max_drift,"Protected scores changed after rounding")
    before,_=_accuracy(x,w,y,b)
    final,gaps=_accuracy(x,actual,y,b)
    gains=np.flatnonzero(final&~before).tolist()
    losses=np.flatnonzero(before&~final).tolist()
    require(gains and not losses,"No retained training gain after storage")
    exclude=fitting_keys(x,None if anchors is None else _examples(anchors),source_inputs)
    rev=project.stage(dict(edits=[op],label=label,limits=limits,exclude=exclude),parent=parent)
    return dict(revision=rev,excluded=len(exclude),training=info,gains=gains,losses=losses,stored=int(final.sum()),
                minimum_margin=min(gaps),protected_max_abs=drift,metrics=metrics)
