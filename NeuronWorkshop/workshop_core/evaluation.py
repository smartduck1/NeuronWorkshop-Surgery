"""Repeated, outcome-aware comparisons of materialized checkpoints.

The schema is independent of model family. Cases and reference grades stay in
the host. The runtime returns only observations. Grades are recomputed before
a checkpoint is promoted. Use evidence only from a runtime and panel you trust.
"""
from __future__ import annotations

from collections import defaultdict
import math
from pathlib import Path
import tempfile
import unicodedata
from . import partition

import numpy as np

from wsp_tools.wsp_live_surgery import trace
from wsp_tools.wsp_chaintrace import compare

from .common import (as_int, canonical, check_digest, digest, keys, load, loads, name_ok, number,
                     require, WorkshopError)
from .formats import open_model
from .history import ROOT
from . import criteria


def panel_spec(panel):
    if isinstance(panel,(str,Path)):
        panel=load(panel)
    panel=loads(canonical(panel))
    keys(panel,["cases"],["version","batches","repeats","context","min_gains","min_sources","name","split"],label="panel")
    require(type(panel.get("version",1)) is int and panel.get("version",1)==1,"Unsupported panel version")
    panel.setdefault("version",1)
    panel.setdefault("batches",[1])
    panel.setdefault("repeats",2)
    panel.setdefault("min_gains",1)
    panel.setdefault("context","fresh")
    name_ok(panel["context"])
    require(panel.get("split","test") in ("test","validation","train"),"Unknown evaluation split")
    as_int(panel["repeats"],"repetitions",2,128)
    as_int(panel["min_gains"],"required gains")
    as_int(panel.get("min_sources",0),"required source groups")
    widths=panel["batches"]
    require(isinstance(widths,list) and widths and all(as_int(k,"batch size",1)for k in widths)
            and len(set(widths))==len(widths),"Use distinct positive batch sizes")
    cases=panel["cases"]
    require(isinstance(cases,list) and cases,"Empty case panel")
    seen=set()
    inputs={}
    for row in cases:
        keys(row,["id","input","accept"],["grade","tolerance","group","protect","protect_checks","families","max_drift","ignore_case","reference_error","min_improvement"],label="case")
        partition.families(row)
        key=name_ok(row["id"],"case ID")
        require(key not in seen,"Duplicate case ID")
        seen.add(key)
        expected=row["accept"]
        require(type(expected)is list and expected and all(x is not None for x in expected),
                "accept must list the allowed answers")
        mode=row.get("grade","exact")
        require(mode in ("exact","text","fold","numeric","items","function")+criteria.METRICS,"Invalid grading policy")
        if mode in criteria.METRICS:
            criteria.validate(row)
        else:
            require(not {"max_drift","ignore_case","reference_error","min_improvement"}.intersection(row),"Metric settings require an output metric")
        if mode in ("text","fold"):
            require(all(type(s)is str and s.strip() for s in expected),"Expected nonempty text alternatives")
        if mode=="numeric":
            require(number(row.get("tolerance",0.0))>=0,"Invalid numeric tolerance")
            for value in expected:
                number(value)
        elif mode not in criteria.METRICS:
            require("tolerance"not in row,"Only numeric comparisons take a tolerance")
        if mode=="items":
            require(len(expected)==1 and type(expected[0])is list and expected[0],
                    "items requires one nonempty vector of exact expected values")
        if mode=="function":
            require(len(expected)==1 and type(expected[0])is list and 1<=len(expected[0])<=4096,
                    "function requires one list of [arguments, expected] checks")
            examples=expected[0]
            require(all(type(e)is list and len(e)==2 and type(e[0])is list and
                     len(e[0])==len(examples[0][0]) for e in examples),"Inconsistent function examples")
            require(len({digest(e[0]) for e in examples})==len(examples),
                    "Use distinct function inputs")
        require(type(row.get("protect",False))is bool,"Invalid protection policy")
        if "protect_checks" in row:
            parts=row["protect_checks"]
            require(mode in ("items","function") and type(parts)is list and parts and
                    all(type(k)is int and 0<=k<len(expected[0])for k in parts) and
                    len(set(parts))==len(parts),"Invalid protected subcase positions")
        name_ok(row.get("group","overall"),"case group")
        # Counting duplicate inputs under different IDs inflates the number of gains.
        source=partition.input_key(row["input"])
        require(source not in inputs, "Duplicate input. Give alternate answers in one accept list.")
        inputs[source]=key
    require(max(widths)<=len(cases),"Batch size exceeds panel size")
    return panel


def _request(panel,width,repeat):
    items=[dict(id=c["id"],input=c["input"])for c in panel["cases"]]
    # Every other repeat reverses order. Further pairs rotate adjacent groups.
    n=len(items)
    offset=repeat//2%n
    items=items[offset:]+items[:offset]
    if repeat%2:
        items=items[::-1]
    return dict(protocol="workshop.inputs.v1",context=panel["context"],batch_size=width,
                repeat=repeat,items=items)


def _grade(case,answer):
    expected=case["accept"]
    policy=case.get("grade","exact")
    if policy in criteria.METRICS:
        e=criteria.error(case,answer)
        return e is not None and e<=case["tolerance"],None
    if policy=="exact":
        return any(canonical(answer)==canonical(v)for v in expected),None
    if policy in ("text","fold"):
        def normalize(s):
            val=" ".join(unicodedata.normalize("NFC",s).split())
            return val.casefold() if policy=="fold" else val
        return   type(answer)is str and normalize(answer) in {normalize(v)for v in expected},None
    if policy=="numeric":
        if type(answer)is str:
            try:
                from decimal import Decimal
                import re
                require(re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[Ee][+-]?[0-9]+)?",answer.strip()),
                        "Not a single numeric answer")
                parsed=Decimal(answer.strip())
                if not parsed.is_finite() or abs(parsed.adjusted())>999:
                    return False,None
            except (ValueError,ArithmeticError):
                return False,None
        elif type(answer)not in (int,float):
            return False,None
        from decimal import Decimal,localcontext
        with localcontext()as c:
            c.prec=2048
            return any(abs(Decimal(str(answer))-Decimal(str(v)))<=Decimal(str(case.get("tolerance",0)))
                       for v in expected),None
    if policy=="function":
        from wsp_tools.code_checks import live_grade
        if type(answer)is not str:
            return False,[False]*len(expected[0])
        result=live_grade(dict(examples=expected[0]),answer)
        return result["ok"],result["checks"]
    if policy=="items":
        correct=expected[0]
        if type(answer)is str and len(answer)<=1<<20:
            try:answer=loads(answer)
            except (ValueError,ArithmeticError,RecursionError):answer=None
        bits=[type(answer)is list and i<len(answer) and canonical(answer[i])==canonical(v)
              for i,v in enumerate(correct)]
        return all(bits) and len(correct)==len(answer),bits
    raise WorkshopError("Unknown grade")


def _rows(panel,session,width,rep,response,*,graded=True):
    request=_request(panel,width,rep)
    keys(response,["protocol","request","rows"])
    require(response["protocol"]=="workshop.responses.v1" and response["request"]==digest(request),
            "Unmatched runtime response")
    data=response["rows"]
    require(isinstance(data,list) and len(data)==len(panel["cases"]), "Unexpected observation count")
    require([v.get("id") for v in data]==[v["id"] for v in request["items"]],
            "Runtime lost or reordered a case")
    by_id={c["id"]:c for c in panel["cases"]}
    rows=[]
    for v in data:
        keys(v,["id","stop","answer"],["tokens","prompt_ids","pieces","scores","trace"])
        key=v["id"]
        case=by_id[key]
        require(v["stop"] in ("stop","length","unknown"),"Unrecognized stop reason")
        full=v["stop"]=="stop"
        require(not full or v["answer"] is not None,"Complete answer is missing")
        measured=graded and case.get("grade")in criteria.METRICS
        if measured:
            err=criteria.error(case,v["answer"])if full else None
            ok,bits=((err is not None and err<=case["tolerance"])if full else None),None
        else:ok,bits=_grade(case,v["answer"]) if full and graded else (None,None)
        if not full and case.get("grade") in ("items","function"):
            bits=[None]*len(case["accept"][0])
        answer=canonical(v["answer"]).decode()
        ids=v["tokens"]if "tokens"in v else list(answer.encode("ascii"))
        prompt=v.get("prompt_ids",list(bytes.fromhex(digest(case["input"]))))
        require(isinstance(ids,list) and 0<len(ids)<=(65536 if "tokens"in v else 2**21) and all(type(x)is int and x>=0 for x in ids),
                "Bad output tokens")
        require(isinstance(prompt,list)and prompt and all(type(x)is int and x>=0 for x in prompt),
                "Bad input tokens")
        row=dict(id=key,context=digest([panel["context"],case["input"]]),
                 tokenizer=digest([session,"tokens"in v]),rubric=digest(case),
                 prompt_ids=prompt,ids=ids,answer=answer,ok=ok,free=True,
                 stop="stop" if full else "length")
        if measured:row["error"]=err
        if bits is not None:
            row["checks"]=bits
        if "pieces" in v:
            require(isinstance(v["pieces"],list) and all(type(s)is str for s in v["pieces"]),"Invalid pieces")
            row["pieces"]=v["pieces"]
        if "scores"in v:
            require("tokens" in v and isinstance(v["scores"],list) and len(v["scores"])==len(ids),
                    "Mismatched score records")
            for i,s in enumerate(v["scores"]):
                keys(s,["k","preferred","emitted","second","logits"])
                require(all(type(s[k]) is int for k in ("k","preferred","emitted","second"))
                        and s["second"]>=0 and s["second"]!=ids[i] and type(s["logits"])is list
                        and len(s["logits"])==2 and all(math.isfinite(number(y)) for y in s["logits"]),
                        "Bad top-two token scores")
            row["scores"]=v["scores"]
        if "trace" in v:
            require(type(v["trace"]) is list and v["trace"],"Empty activation trace")
            names=set()
            for t in v["trace"]:
                keys(t,["layer","values"])
                key2=name_ok(t["layer"])
                require(key2 not in names and type(t["values"])is list and t["values"] and
                        all(math.isfinite(number(x))for x in t["values"]),"Bad activation observation")
                names.add(key2)
            row["trace"]=v["trace"]
        rows.append(row)
    return {r["id"]:r for r in rows}


def cascade(a,b):
    """Locate first measured change. A trace alone is not proof of a causal mechanism."""
    left=a.get("trace",[])
    right=b.get("trace",[])
    require([i["layer"]for i in left]==[i["layer"]for i in right],"Incomparable activation paths")
    changed=[]
    for x,y in zip(left,right):
        v,w=np.array(x["values"],np.float64),np.array(y["values"],np.float64)
        require(v.shape==w.shape,"Incomparable activation shapes")
        d=np.abs(v-w)
        if np.any(d):
            changed.append(dict(layer=x["layer"],count=int(np.count_nonzero(d)),
                                max_abs=float(d.max()),peak_index=int(d.argmax())))
    return changed


def _summarize(payload):
    panel=panel_spec(payload["panel"])
    labels=payload["lineage"]
    require(isinstance(labels,list) and len(labels)>=2 and labels[0]==ROOT and len(labels)==len(set(labels))
            and all(check_digest(x) for x in labels[1:]) and labels[-1]==payload["revision"],
            "Bad branch or missing ancestors")
    sessions=payload["runs"]
    require(type(sessions)is dict and set(sessions)==set(labels),"Missing branch observations")
    passes=[(w,j)for w in panel["batches"] for j in range(panel["repeats"])]
    tables={}
    by_id={c["id"]:c for c in panel["cases"]}
    for key in labels:
        obs=sessions[key]
        require(isinstance(obs,list) and len(obs)==len(passes),"Incomplete repeats")
        tables[key]=[_rows(panel,payload["runtime"],w,j,r) for (w,j),r in zip(passes,obs)]
    details=[]
    groups=defaultdict(lambda:dict(questions=0,gains=0,losses=0))
    trace0=trace([dict(name=rev,parent=labels[i-1] if i else None,rows=list(tables[rev][0].values()))
                  for i,rev in enumerate(labels)])
    unstable=set()
    for key,case in by_id.items():
        trials=[[obs[key]for obs in tables[rev]]for rev in labels]
        before,after=trials[0],trials[-1]
        answers=[t for group in trials for t in group]
        if any(r["ok"]is None for r in answers):
            unstable.add(key)
        for group in trials:
            for a in group[1:]:
                diff=compare(group[0],a,details=False)
                if diff["state"]!="equal" and not diff["rewritten"]:
                    unstable.add(key)
                if group[0].get("checks")!=a.get("checks"):
                    unstable.add(key)
        for rec in answers[1:]:
            compare(before[0],rec,details=False)
        saved=all(x["ok"]is True for x in after)
        required=case.get("protect",False) or any(r["ok"]is True for group in trials[:-1] for r in group)
        bits=[]
        if "checks"in before[0]:
            for i in range(len(before[0]["checks"])):
                if ((i in case.get("protect_checks",()) or
                     any(r["checks"][i]is True for group in trials[:-1] for r in group))
                        and any(r["checks"][i]is not True for r in after)):
                    bits.append(i)
        quality=criteria.profile(case,trials,labels) if "error" in before[0]else None
        lost=bool((required and not saved) or bits or (quality and quality["blocked"]))
        gain=not lost and saved and key not in unstable and (
            all(r["ok"]is False for r in before) or bool(quality and quality["gain"]))
        fork=compare(before[0],after[0],details=False)
        cause=cascade(before[0],after[0])
        group=case.get("group","overall")
        groups[group]["questions"]+=1
        groups[group]["gains"]+=int(gain)
        groups[group]["losses"]+=int(lost)
        details.append(dict(id=key,group=group,before=all(x["ok"]is True for x in before),after=saved,
                        gain=gain,required=required,loss=lost,subcase_losses=bits,review=key in unstable,
                        rewrite=fork["rewritten"],change=fork,activation_changes=cause,
                        first_loss=trace0[-1]["first_losses"].get(key)))
        if quality is not None:details[-1]["quality"]=quality
    def selected(field):
        return sorted(r["id"]for r in details if r[field])
    gains,losses=selected("gain"),selected("loss")
    passed=not unstable and not losses and len(gains)>=panel["min_gains"]
    metadata={}
    if "min_sources" in panel or any(partition.families(row)for row in panel["cases"]):
        families=partition.clusters(panel)
        bad=set(losses)|unstable
        good=set(gains)
        metadata["sources"]=dict(groups=len(families),with_gain=sum(bool(good.intersection(f)) and not bad.intersection(f) for f in families),
                         with_loss_or_review=sum(bool(bad.intersection(f))for f in families))
        passed=passed and metadata["sources"]["with_gain"]>=panel.get("min_sources",0)
    return dict(**metadata,passed=passed,eligible=passed and panel.get("split","test")=="test",
                questions=len(details),passes_per_revision=len(passes),repetitions=panel["repeats"],
                batches=panel["batches"],baseline=len(selected("before")),candidate=len(selected("after")),
                gains=gains,losses=losses,rewrites=selected("rewrite"),review=sorted(unstable),
                groups=dict(groups),cases=details,chain=trace0)


def observe(path,runner,panel):
    from .runners import bind
    predict=bind(path,runner)
    rows=[]
    for w in panel["batches"]:
        for j in range(panel["repeats"]):
            request=_request(panel,w,j)
            raw=predict(loads(canonical(request)))
            result=loads(canonical(raw))
            _rows(panel,runner.identity,w,j,result)
            rows.append(result)
    return rows


def evaluate(project,revision,panel,runner,*,temp_dir=None):
    """Run the entire lineage, two or more times per condition, using fresh on-disk models."""
    spec=panel_spec(panel)
    require(revision!=ROOT,"Select a non-base checkpoint")
    partition.guard(project.ledger,revision,spec)
    checkpoint_ids=[ROOT]+[rev for rev,_ in project.ledger.path(revision)]
    project.verify_base()
    payload=dict(type="workshop.evaluation.v1",base=project.base_id,revision=revision,
                 schema=project.model.schema(),tensor_id=project.logical_id(revision),
                 runtime=name_ok(runner.identity),panel=spec,lineage=checkpoint_ids,runs={})
    for rev in checkpoint_ids:
        with tempfile.TemporaryDirectory(dir=temp_dir,prefix="nw-check-")as tmp:
            fresh=project._materialize(rev,Path(tmp)/"model")
            snap=fresh.snapshot()
            payload["runs"][rev]=observe(fresh.path,runner,spec)
            if hasattr(project,"_check_materialized"):
                project._check_materialized(fresh,snap)
            else:
                require(open_model(fresh.path,trusted=project.trusted).snapshot()==snap,"Runtime modified checkpoint data")
            require(payload["runtime"]==runner.identity,"Runtime identity changed")
    project.verify_base()
    verdict=_summarize(payload)
    return dict(payload=payload,summary=verdict,id=digest(payload))


def check_evidence(evidence):
    report=load(evidence,limit=512<<20) if isinstance(evidence,(str,Path))else evidence
    keys(report,["payload","summary","id"])
    payload=report["payload"]
    keys(payload,["type","base","revision","schema","tensor_id","runtime","panel","lineage","runs"])
    require(report["id"]==digest(payload) and payload["type"]=="workshop.evaluation.v1","Damaged evaluation")
    for key in ("base","revision","schema","tensor_id"):
        check_digest(payload[key])
    recomputed=_summarize(payload)
    require(digest(report["summary"])==digest(recomputed),"Reported grade differs from the replayed evidence")
    return payload,recomputed


def verify_evidence(evidence,base,revision):
    payload,result=check_evidence(evidence)
    require(payload["base"]==base and payload["revision"]==revision,"Evaluation belongs to another model or edit")
    require(result["eligible"],"The candidate has no passing final test panel")
    return payload


def replay_check(evidence,runner):
    """Build a post-bake callback. Run fresh trials and require the same or equivalent correct answers."""
    payload,evidence_score=check_evidence(evidence)
    require(payload["runtime"]==runner.identity,"Use the original evaluation runtime")
    def run(path):
        alt=dict(payload)
        alt["runs"]=dict(alt["runs"])
        new=observe(path,runner,alt["panel"])
        alt["runs"][alt["revision"]]=new
        result=_summarize(alt)
        if not result["eligible"]:
            return False
        for a,b in zip(evidence_score["cases"],result["cases"],strict=True):
            q=a.get("quality")
            if q and q["max_drift"] is not None and q["after"] is not None:
                v=b["quality"]["after"]
                if v is None or v>q["after"]+q["max_drift"]:
                    return False
            if a["gain"] and not b["gain"]:
                return False
        panel=payload["panel"]
        passes=[(w,j) for w in panel["batches"]for j in range(panel["repeats"])]
        for (w,j),before,after in zip(passes,payload["runs"][payload["revision"]],new):
            x,y=(_rows(panel,runner.identity,w,j,r)for r in (before,after))
            for k in x:
                delta=compare(x[k],y[k],details=False)
                if delta["state"]!="equal" and not delta["rewritten"]:
                    return False
        return True
    return run
