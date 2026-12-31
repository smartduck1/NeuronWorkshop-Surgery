"""Resumable, outcome-guided search over named groups of physical edits.

This runs only while requested. It changes no live model. A STOP file is checked
between trials. Only a frozen winner can see an independent test panel. The
reports include local prompts and observations and should be treated as private.
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import os
import time
from .partition import input_key as _input_key, guard, panel_keys, training_keys as training_keys
import numpy as np

from .common import (WorkshopError,as_int,canonical,digest,hashfile,inside,is_link,
                     json_new,keys,load,loads,name_ok,number,publish_dir,require,write_new)
from .edits import edits_by_tensor
from .evaluation import (_rows,check_evidence,evaluate,panel_spec)
from workshop_lab.recovery import search


@contextmanager
def _exclusive(root):
    """A kernel lock releases even after process death. The data journal is append-only."""
    import sys
    with inside(root,"writer.lock").open("r+b") as f:
        if sys.platform=="emscripten":
            # Each worker owns its own virtual drive. Guard re-entry within that drive.
            mark=inside(root,".writer-active",file=False)
            lock=mark.mkdir
            release=mark.rmdir
        elif os.name=="nt":
            import msvcrt
            lock=lambda:msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            release=lambda:msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
        else:
            import fcntl
            lock=lambda:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            release=lambda:fcntl.flock(f,fcntl.LOCK_UN)
        try:
            lock()
        except OSError as exc:
            raise WorkshopError("Another campaign writer is active")from exc
        try:
            yield
        finally:
            release()


def _files(data,root):
    out={}
    def walk(obj):
        if type(obj)is dict:
            if "file"in obj:
                key=name_ok(obj["file"])
                if key not in out:
                    out[key]=hashfile(inside(root,key))
            for v in obj.values():
                walk(v)
        elif type(obj)is list:
            for item in obj:walk(item)
    walk(data)
    return out


def split_group(group,*,chunk=1):
    """Turn a suspected group into independent edits or smaller inline scatter operations."""
    keys(group,["name","edits"])
    name=name_ok(group["name"])
    as_int(chunk,"chunk",1)
    seq=[]
    for op in group["edits"]:
        if op.get("op")=="scatter" and isinstance(op.get("value"),list):
            require(len(op["indices"])==len(op["value"]) and len(op["indices"]),
                    "Scatter values and positions disagree")
            seq.extend(dict(op,indices=[i],value=[v])for i,v in zip(op["indices"],op["value"]))
        else:
            seq.append(op)
    return [dict(name=f"{name}/{j//chunk+1}",edits=seq[j:j+chunk])for j in range(0,len(seq),chunk)]


def _outcomes(payload,rev):
    checks={}
    verdicts={}
    measured={}
    passes=[(w,k)for w in payload["panel"]["batches"]for k in range(payload["panel"]["repeats"])]
    for (width,j),obs in zip(passes,payload["runs"][rev],strict=True):
        rows=_rows(payload["panel"],payload["runtime"],width,j,obs)
        for name,row in rows.items():
            verdicts.setdefault(name,[]).append(row["ok"])
            if "error" in row:measured.setdefault(name,[]).append(row["error"])
            for n,value in enumerate(row.get("checks",[])):
                checks.setdefault((name,n),[]).append(value)
    return dict(correct=sorted(k for k,v in verdicts.items() if all(a is True for a in v)),
                subcases=sorted([k,j]for (k,j),v in checks.items() if all(a is True for a in v)),
                errors={k:max(v) if None not in v else None for k,v in measured.items()},
                fingerprint=digest([verdicts,measured,[[k,j,v]for (k,j),v in sorted(checks.items())]]))


def _manifest(plan,validation,project,runner,parent,root):
    plan=loads(canonical(plan))
    keys(plan,["groups"],["references","goals","start","seed","limits","budget","exclude","binding"],
         label="campaign")
    from .edits import verify_binding
    verify_binding(project,parent,plan)
    panel=panel_spec(validation)
    require(panel.get("split")=="validation","Designate a validation split before searching")
    cases={c["id"]for c in panel["cases"]}
    xs={_input_key(c["input"])for c in panel["cases"]}
    require(len(xs)==len(cases),"Repeated normalized validation input")
    groups=plan["groups"]
    require(type(groups)is list and 1<=len(groups)<=4096,"Choose 1 to 4096 switch groups")
    names=set()
    for group in groups:
        keys(group,["name","edits"])
        label=name_ok(group["name"])
        require(label not in names,"Duplicate group name")
        names.add(label)
        by_name=edits_by_tensor(dict(edits=group["edits"],limits=plan.get("limits",{})))
        for tensor in by_name:
            project.model.slot(tensor)
    for key in ("references","start","goals","exclude"):
        choices=plan.setdefault(key,[])
        require(type(choices)is list and all(type(v)is str for v in choices)and
                len(set(choices))==len(choices),f"Expected distinct {key}")
    require(len(plan["references"])<=64,"At most 64 additional reference masks")
    for key in plan["references"]+plan["start"]:
        require(len(key)==len(groups)and set(key)<=set("01")and "1"in key,"Invalid proposed switch mask")
    require(set(plan["goals"])<=cases,"Unknown evaluation goal")
    require(all(len(h)==64 and set(h)<=set("0123456789abcdef")for h in plan["exclude"]),
            "exclude expects normalized training input hashes")
    require(not set(panel_keys(panel)).intersection(plan["exclude"]),"Validation inputs overlap excluded training observations")
    as_int(plan.setdefault("seed",41237),"seed",0,2**53-1)
    as_int(plan.setdefault("budget",512),"candidate budget",1,8192)
    guard(project.ledger,parent,panel)
    project.ledger.path(parent)
    return dict(type="workshop.search.v1",base=project.base_id,parent=parent,
                runtime=name_ok(runner.identity),sources=_files(plan,root),plan=plan,panel=panel)


class Campaign:
    """A single append-only model search. Reopen with the same plan or with reopen()."""

    def __init__(self,project,folder,plan,validation,runner,*,parent="base",source_dir=None):
        if isinstance(plan,(str,Path)):
            source=Path(plan).resolve(strict=True)
            plan=load(source)
            if source_dir is None:source_dir=source.parent
        self.source_dir=Path(source_dir or Path.cwd()).resolve(strict=True)
        self.project=project
        self.runner=runner
        manifest=_manifest(plan,validation,project,runner,parent,self.source_dir)
        self.folder=Path(folder).absolute()
        require(not is_link(self.folder),"Choose an unlinked campaign directory")
        if project.model.path.is_dir():
            require(not self.folder.resolve().is_relative_to(project.model.path),
                    "Keep campaign files outside the base model")
        require(not self.folder.resolve().is_relative_to(project.root/"revisions"),
                "Keep campaign files outside the revisions folder")
        self.id=digest(manifest)
        if not self.folder.exists():
            with publish_dir(self.folder)as tmp:
                json_new(tmp/"search.json",dict(id=self.id,manifest=manifest))
                (tmp/"trials").mkdir()
                write_new(tmp/"writer.lock",b"0")
        self.manifest=manifest
        self.plan=manifest["plan"]
        self.validation=manifest["panel"]
        self.parent=parent
        self.labels=[v["name"]for v in self.plan["groups"]]
        self.n=len(self.labels)
        self.zero="0"*self.n
        self._check()

    @classmethod
    def reopen(cls,project,folder,runner,*,source_dir=None):
        """Resume or verify from recorded settings. Pass source_dir if there are relative tensor files."""
        original=load(inside(folder,"search.json"))
        spec=original["manifest"]
        require(original["id"]==digest(spec),"Damaged search identity")
        return cls(project,folder,spec["plan"],spec["panel"],runner,parent=spec["parent"],source_dir=source_dir)

    def _check(self):
        self.project.verify_base()
        m=load(inside(self.folder,"search.json"))
        require(m["id"]==self.id==digest(m["manifest"])==digest(self.manifest),
                "Search identity changed. Use the original model, validation, inputs, plan and runtime.")
        require(self.runner.identity==self.manifest["runtime"],"Runtime changed")
        require(_files(self.plan,self.source_dir)==self.manifest["sources"],
                "An edit source changed. Restore or start a new campaign.")

    def _trial(self,mask,source,prev,temp_dir):
        require(set(mask)<=set("01") and len(mask)==self.n and mask!=self.zero,"Invalid trial")
        row=dict(mask=mask,source=source,parent=prev,campaign=self.id)
        edits=[op for active,g in zip(mask,self.plan["groups"]) if active=="1"for op in g["edits"]]
        recipe=dict(label="search "+self.id[:10]+" "+(mask if self.n<256 else digest(mask)),
                    edits=edits,limits=self.plan.get("limits",{}),exclude=self.plan["exclude"],
                    validation=panel_keys(self.validation))
        self._check()
        try:
            rev=self.project.stage(recipe,parent=self.parent,source_dir=self.source_dir)
        except WorkshopError as exc:
            # A limit hit or cancellation is useful to the search. Integrity
            # errors, invalid targets, missing donor files and bad plans stop it.
            if not str(exc).startswith(("Exceeded ","No numerical change survived")):
                raise
            row.update(blocked=str(exc))
            return row,None
        report=evaluate(self.project,rev,self.validation,self.runner,temp_dir=temp_dir)
        row.update(revision=rev,report=report["id"])
        return row,report

    def _validate(self,row,report,prev,control):
        require(row["campaign"]==self.id and row["parent"]==prev,"Unmatched trial chain")
        mask=row["mask"]
        require(type(mask)is str and len(mask)==self.n and set(mask)<=set("01")and mask!=self.zero,
                "Invalid stored trial")
        if "blocked"in row:
            keys(row,["campaign","mask","source","parent","blocked"])
            require(report is None,"Blocked trial has results")
            return dict(**row,usable=False,eligible=False),control
        keys(row,["campaign","mask","source","parent","revision","report"])
        payload,score=check_evidence(report)
        rev=row["revision"]
        require(row["report"]==report["id"] and payload["revision"]==rev and
                payload["base"]==self.project.base_id and payload["runtime"]==self.runner.identity and
                payload["panel"]==self.validation and payload["lineage"][-2]==self.parent and
                payload["lineage"]==["base"]+[k for k,_ in self.project.ledger.path(rev)] and
                self.project.logical_id(rev)==payload["tensor_id"],"Trial evidence does not match this search")
        current=_outcomes(payload,self.parent)
        outcome=_outcomes(payload,rev)
        require(control is None or control==current,"Control grades drifted between trials. Inspect the runtime.")
        return dict(**row,usable=not score["review"],eligible=score["passed"],
                    correct=outcome["correct"],subcases=outcome["subcases"],errors=outcome["errors"],
                    gains=score["gains"],losses=score["losses"],review=score["review"]),current

    def _read(self):
        self._check()
        prev=self.id
        trials={}
        control=None
        root=inside(self.folder,"trials",file=False)
        folders=sorted(p.name for p in root.iterdir()if not p.name.startswith("."))
        for i,name in enumerate(folders):
            require(name==f"{i:09d}","Missing or unexpected trial")
            f=inside(root,name,file=False)
            item=load(inside(f,"record.json"))
            row=item["row"]
            require(item["id"]==digest(row),"Corrupt trial receipt")
            report=None if "blocked"in row else load(inside(f,"evidence.json"),limit=512<<20)
            detail,control=self._validate(row,report,prev,control)
            require(row["mask"]not in trials,"Repeated trial")
            trials[row["mask"]]=detail
            prev=item["id"]
        return trials,control,prev

    def _priorities(self,trials,control):
        required=set(control["correct"]if control else [])
        checks=set(map(tuple,control["subcases"]if control else []))
        missing=[]
        for mask in self.plan["references"]:
            r=trials.get(mask)
            if not r or not r["usable"]:
                missing.append(mask)
                continue
            required.update(r["correct"])
            checks.update(map(tuple,r["subcases"]))
        return required,checks,missing

    def _rank(self,trials,control):
        required,parts,missing=self._priorities(trials,control)
        rows=[]
        bounds={}
        for k in self.plan["references"]:
            if k not in missing:
                for name,e in trials[k]["errors"].items():
                    if e is not None:bounds[name]=min(e,bounds.get(name,e))
        drift={c["id"]:bounds[c["id"]]+c["max_drift"] for c in self.validation["cases"]
               if "max_drift" in c and c["id"] in bounds}
        for mask,info in trials.items():
            if not info["usable"]:continue
            lost=sorted(required-set(info["correct"]))
            lost.extend(k for k,e in drift.items() if info["errors"][k] is None or info["errors"][k]>e)
            incomplete=sorted([k,i]for k,i in parts-set(map(tuple,info["subcases"])))
            goals=sorted(set(self.plan["goals"])-set(info["correct"]))
            ready=info["eligible"] and not(lost or goals or incomplete or missing)
            rows.append(dict(mask=mask,revision=info["revision"],eligible=ready,gains=info["gains"],
                       losses=sorted(set(info["losses"])|set(lost)),missed=goals,
                       subcase_losses=incomplete,score=len(info["correct"])))
        return sorted(rows,key=lambda r:(not r["eligible"],len(r["losses"]),len(r["subcase_losses"]),
                                       len(r["missed"]),-r["score"],r["mask"].count("1"),r["mask"]))

    def _next(self,trials,control,strategy="search"):
        for k in self.plan["references"]+self.plan["start"]:
            if k not in trials:return k,"preset"
        for i in range(self.n):
            k=self.zero[:i]+"1"+self.zero[i+1:]
            if k not in trials:return k,"isolate"
        all_on="1"*self.n
        if all_on not in trials:return all_on,"joint"
        if self.n<=20 and len(trials)+1>=1<<self.n:return None,None
        if strategy=="credit":
            from .credit import priority
            choices=priority(self.labels,[self.zero,*trials])
            if not choices:return None,None
            return choices[0]["mask"],dict(strategy=strategy,**choices[0])
        budget=self.plan["budget"]
        seed=self.plan["seed"]+len(trials)
        if self.n<=16 and (1<<self.n)<=budget+len(trials)+1:
            pool=[format(i,f"0{self.n}b")for i in range(1,1<<self.n)]
        else:
            pool=search._sample([self.zero,*trials],self.n,budget,np.random.default_rng(seed))
        pool=sorted(set(pool)-{self.zero}-trials.keys())
        if not pool and self.n<=20:
            for i in range(1,1<<self.n):
                k=format(i,f"0{self.n}b")
                if k not in trials:
                    pool.append(k)
                    if len(pool)>=budget:break
        if not pool:return None,None
        if not control:return pool[0],"explore"
        chosen=set(self.plan["references"])
        chosen.update(r["mask"]for r in self._rank(trials,control)[:96])
        chosen.update(list(trials)[-96:])
        fields=sorted(c["id"]for c in self.validation["cases"])
        measured={k:dict.fromkeys(fields,0)for k in [self.zero]}
        for k in control["correct"]:measured[self.zero][k]=1
        for k in sorted(chosen):
            if k in trials and trials[k]["usable"]:
                good=set(trials[k]["correct"])
                measured[k]={c:int(c in good)for c in fields}
        protected,_,_=self._priorities(trials,control)
        p=search.propose(measured,count=1,budget=budget,candidates=pool,seed=seed,
                         primary=self.plan["goals"],guards=protected)[0]
        return p["name"],p

    def _overview(self,trials,control,prev):
        rows=self._rank(trials,control)
        best=rows[0]if rows and rows[0]["eligible"]else None
        blocked={k:r["blocked"]for k,r in trials.items()if "blocked"in r}
        unresolved={k:r["review"]for k,r in trials.items()if r.get("review")}
        return dict(campaign=self.id,head=prev,measured=len(trials),blocked=blocked,
                    pending_review=unresolved,missing_references=self._priorities(trials,control)[2],
                    winner=best,labels=self.labels,ranking=rows)

    def run(self,steps=1,*,seconds=None,temp_dir=None,on_trial=None,stop=None,strategy="search"):
        """Resume. Time limits are checked between complete, verified trials."""
        require(strategy in ("search","credit"),"Choose search or credit as the strategy")
        as_int(steps,"additional trial count",0)
        require(seconds is None or number(seconds)>0,"Invalid time budget")
        start=time.monotonic()
        with _exclusive(self.folder):
            trials,control,prev=self._read()
            reason="step limit"
            completed=0
            for _ in range(steps):
                if (self.folder/"selection").exists():
                    reason="frozen"
                    break
                if (self.folder/"STOP").exists() or (stop is not None and stop()):
                    reason="stop requested"
                    break
                if seconds is not None and time.monotonic()-start>=seconds:
                    reason="time limit"
                    break
                mask,source=self._next(trials,control,strategy=strategy)
                if mask is None:
                    reason="no remaining proposals"
                    break
                row,report=self._trial(mask,source,prev,temp_dir)
                detail,control=self._validate(row,report,prev,control)
                self._check()
                tag=digest(row)
                with publish_dir(self.folder/"trials"/f"{len(trials):09d}")as tmp:
                    if report:
                        json_new(tmp/"evidence.json",report)
                    json_new(tmp/"record.json",dict(row=row,id=tag))
                prev=tag
                completed+=1
                trials[mask]=detail
                if on_trial is not None:
                    on_trial(loads(canonical(detail)))
            status=self._overview(trials,control,prev)
            if (self.folder/"selection").exists():
                require(load(inside(self.folder,"selection/decision.json"))==status,"Frozen record changed")
            return dict(status,reason=reason,completed=completed)

    def freeze(self):
        """Lock one measured choice. More trials require a separate search directory."""
        with _exclusive(self.folder):
            trials,control,prev=self._read()
            data=self._overview(trials,control,prev)
            require(data["winner"],"No eligible measured configuration")
            dest=self.folder/"selection"
            if dest.exists():
                require(load(inside(dest,"decision.json"))==data,"Selection changed")
            else:
                with publish_dir(dest)as tmp:
                    json_new(tmp/"decision.json",data)
            return data["winner"]

    def confirm(self,test,*,temp_dir=None):
        """Test the already frozen choice once. An interrupted run must reuse the pinned panel."""
        with _exclusive(self.folder):
            trials,control,prev=self._read()
            decision=self._overview(trials,control,prev)
            require((self.folder/"selection").exists()and decision["winner"] and
                    decision==load(inside(self.folder,"selection/decision.json")),
                    "Freeze a validation winner before opening the test set")
            panel=panel_spec(test)
            require(panel.get("split")=="test","Provide an explicit test split")
            blocked=set(panel_keys(self.validation))|set(self.plan["exclude"])
            test_keys=panel_keys(panel)
            require(not blocked.intersection(test_keys),
                    "Remove duplicate or overlapping test inputs")
            pin=dict(decision=digest(decision),panel=digest(panel))
            fixed=self.folder/"test-pin"
            if fixed.exists():
                require(load(inside(fixed,"pin.json"))==pin,"A different final panel was already pinned")
            else:
                with publish_dir(fixed)as tmp:
                    json_new(tmp/"pin.json",pin)
            rev=decision["winner"]["revision"]
            # The candidate cannot be changed now. Check reference branches on
            # these same held-out inputs before grading the locked candidate.
            protected=set()
            parts={}
            bounds={}
            for i,mask in enumerate(self.plan["references"]):
                ref=trials[mask]["revision"]
                dest=self.folder/f"comparison-{i:03d}"
                if not dest.exists():
                    # Never let a report for a losing reference serve as final evidence.
                    other=evaluate(self.project,ref,dict(panel,split="validation"),self.runner,temp_dir=temp_dir)
                    with publish_dir(dest)as tmp:
                        json_new(tmp/"evidence.json",other)
                item=load(inside(dest,"evidence.json"),limit=512<<20)
                observed,summary=check_evidence(item)
                require(observed["panel"]==dict(panel,split="validation") and
                        observed["base"]==self.project.base_id and observed["runtime"]==self.runner.identity and
                        observed["revision"]==ref and observed["tensor_id"]==self.project.logical_id(ref)
                        and not summary["review"],"Unusable final reference observation")
                data=_outcomes(observed,ref)
                protected.update(data["correct"])
                for name,e in data["errors"].items():
                    if e is not None:bounds[name]=min(e,bounds.get(name,e))
                for case,sub in data["subcases"]:
                    parts.setdefault(case,set()).add(sub)
            for case in panel["cases"]:
                name=case["id"]
                if "max_drift" in case and name in bounds:
                    case["reference_error"]=min(bounds[name],case.get("reference_error",bounds[name]))
                if name in protected:
                    case["protect"]=True
                if name in parts:
                    case["protect_checks"]=sorted(parts[name].union(case.get("protect_checks",[])))
            out=self.folder/"test"
            if not out.exists():
                report=evaluate(self.project,rev,panel,self.runner,temp_dir=temp_dir)
                with publish_dir(out)as tmp:
                    json_new(tmp/"evidence.json",report)
            report=load(inside(out,"evidence.json"),limit=512<<20)
            payload,_=check_evidence(report)
            require(payload["revision"]==rev and payload["base"]==self.project.base_id and
                    payload["panel"]==panel and payload["runtime"]==self.runner.identity and
                    payload["tensor_id"]==self.project.logical_id(rev) and
                    payload["lineage"]==["base"]+[k for k,_ in self.project.ledger.path(rev)],
                    "Final report does not match the sealed branch")
            return report

    def diagnose(self,case,**options):
        """Audit measured outcomes, factorial interactions, traces and existing alternatives."""
        from .interventions import diagnose
        return diagnose(self,case,**options)

    def effects(self):
        """Matched on/off comparisons. A flip may help and harm the same case in different contexts."""
        with _exclusive(self.folder):
            trials,control,_=self._read()
        if not control:return []
        work={self.zero:set(control["correct"])}
        work.update({k:set(r["correct"])for k,r in trials.items()if r["usable"]})
        rows=[]
        for i,label in enumerate(self.labels):
            changes=[]
            plus=set()
            minus=set()
            for x,prior in sorted(work.items()):
                other=x[:i]+"1"+x[i+1:]
                if x[i]=="0"and other in work:
                    saved=work[other]
                    plus.update(saved-prior)
                    minus.update(prior-saved)
                    changes.append(dict(off=x,on=other,gains=sorted(saved-prior),losses=sorted(prior-saved)))
            rows.append(dict(name=label,comparisons=changes,gains=sorted(plus),losses=sorted(minus),
                             reversals=sorted(plus&minus)))
        return rows
