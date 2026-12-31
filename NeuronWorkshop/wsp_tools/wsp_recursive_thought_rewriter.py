"""Run an interruptible sequence of independently restarted answer revisions.

This port works on observable final answers. The model sees one input and
its own prior answer with optional pass counts, never a reference answer or
another attempt. Only training prompts are accepted. Start with RewriteRun
and call run again with the same inputs and identity to resume a journal.
"""
from __future__ import annotations
from pathlib import Path
from collections import Counter,defaultdict
import re
import time

from workshop_core.campaign import _exclusive
from workshop_core.common import (as_int,name_ok,number,keys,require,inside,is_link,
    load,loads,canonical,digest,json_new,publish_dir,write_new)
from workshop_core.evaluation import _grade
from workshop_core.teacher import _training,_select,save_lessons


def _public(value):
    if type(value)is not str:return value
    # Keep only the final answer. Reject malformed sections or missing public output.
    stack=[]
    result=[]
    start=0
    for token in re.finditer(r"<(/?)(think|analysis|note|reasoning)\s*>",value,re.I):
        if not stack:result.append(value[start:token.start()])
        tag=token.group(2).lower()
        if token.group(1):
            require(stack and stack.pop()==tag,"Unbalanced annotation")
        else:stack.append(tag)
        start=token.end()
    if stack:return None
    result.append(value[start:])
    return "".join(result).strip()or None


def _outcome(row,response):
    reply=loads(canonical(response))
    keys(reply,["answer","stop"])
    stop=reply["stop"]
    require(stop in ("length","stop","unknown"),"Declare whether the answer is complete")
    answer=_public(reply["answer"])if stop=="stop"else None
    if answer is None:
        return dict(answer=None,correct=None,checks=None,stop="unknown"if stop=="stop"else stop)
    accept,bits=_grade(row,answer)
    return dict(answer=answer,correct=accept,checks=bits,stop=stop)


def _transition(before,after):
    if before["correct"]is None or after["correct"]is None:return "incomplete"
    if before["correct"]and not after["correct"]:return "lost"
    if not before["correct"]and after["correct"]:return "recovered"
    if before["correct"]:
        return "retained"if digest(before["answer"])==digest(after["answer"])else "correct alternative"
    if before["checks"] is not None:
        prior={i for i,v in enumerate(before["checks"])if v}
        now={i for i,v in enumerate(after["checks"])if v}
        if prior<now:return "partial gain"
        if now<prior:return "partial loss"
        if prior!=now:return "mixed checks"
    return "still incorrect"


class RewriteRun:
    """One on-disk experiment bound to a training panel, generator and reset policy.

    propose(request) returns {"answer": value, "stop": "stop"}. Run at least
    two independent attempts. Stopping or a failed callback leaves finished
    proposals in place. The journal contains training answers. Keep it private.
    """

    def __init__(self,folder,panel,identity,*,attempts=3,rounds=2,minimum=2,feedback=True):
        self.root=Path(folder).absolute()
        require(not is_link(self.root),"Use a local unlinked training folder")
        self.panel=_training(panel)
        self.attempts=as_int(attempts,"restarts",2,256)
        self.rounds=as_int(rounds,"rounds",1,256)
        self.minimum=as_int(minimum,"minimum confirmations",2,attempts)
        require(type(feedback)is bool,"Feedback must be a boolean")
        self.feedback=feedback
        self.total=len(self.panel["cases"])*attempts*rounds
        require(self.total<=10_000_000,"Split the panel into smaller runs")
        self.identity=name_ok(identity)
        self.id=digest(self._manifest())
        if not self.root.exists():
            with publish_dir(self.root)as loc:
                json_new(loc/"setup.json",dict(id=self.id,manifest=self._manifest()))
                (loc/"observations").mkdir()
                write_new(loc/"writer.lock",b"0")
        self._check()

    def _manifest(self):
        return dict(type="workshop.rewrites.v1",training=digest(self.panel),generator=self.identity,
            attempts=self.attempts,rounds=self.rounds,minimum=self.minimum,feedback=self.feedback)

    def _check(self):
        record=load(inside(self.root,"setup.json"))
        require(self.id==record["id"]==digest(record["manifest"])==digest(self._manifest()),
                "Changed training examples, generator or restart settings")

    def _point(self,index):
        k,turn=divmod(index,self.rounds)
        j,attempt=divmod(k,self.attempts)
        return self.panel["cases"][j],attempt,turn

    def _question(self,index,last):
        row,attempt,turn=self._point(index)
        sample=dict(input=row["input"],attempt=attempt,round=turn,previous=None)
        if turn:
            prior=dict(answer=last["answer"],stop=last["stop"])
            if self.feedback:
                prior.update(correct=last["correct"],passed_parts=None if last["checks"]is None else sum(last["checks"]))
            sample["previous"]=prior
        return sample

    def _load(self):
        self._check()
        prev=self.id
        results=[]
        loc=inside(self.root,"observations",file=False)
        files=sorted(p.name for p in loc.iterdir()if not p.name.startswith("."))
        require(len(files)<=self.total,"Unexpected answers in journal")
        for i,name in enumerate(files):
            require(name==f"{i:09d}","Missing or unexpected teaching round")
            item=load(inside(loc,name+"/answer.json"))
            record=item["record"]
            require(prev==record["parent"]and item["id"]==digest(record),"Damaged teaching chain")
            q=self._question(i,results[-1]if results else None)
            require(record["index"]==i and record["question"]==digest(q),"Inconsistent prompt sequence")
            row,_,_=self._point(i)
            answer=record["observation"]
            require(_outcome(row,dict(answer=answer["answer"],stop=answer["stop"]))==answer,
                    "Grade changed during teaching")
            results.append(answer)
            prev=item["id"]
        return results,prev

    def _summary(self,results,head):
        # At most one observation per answer from any single restart.
        unique={}
        transitions=Counter()
        changes=[]
        for index,response in enumerate(results):
            row,attempt,turn=self._point(index)
            if response["correct"]is not None:
                key=(row["id"],attempt,digest(response["answer"]))
                if key not in unique:
                    unique[key]=dict(id=row["id"],source=f"attempt-{attempt}",answer=response["answer"],
                                     ok=response["correct"],checks=response["checks"])
            if turn:
                state=_transition(results[index-1],response)
                transitions[state]+=1
                if state in ("lost","recovered","partial loss","partial gain","mixed checks"):
                    changes.append(dict(id=row["id"],attempt=attempt,round=turn,transition=state))
        report=_select(self.panel,list(unique.values()),self.minimum)
        report.update(transcript=head,recorded=len(results),planned=self.total,complete=len(results)==self.total,
                       transitions=dict(transitions),changes=changes,generator=self.identity,
                       restarts=self.attempts,rounds=self.rounds,feedback=self.feedback)
        return report

    def report(self):
        """Recheck every stored grade without running the generator again."""
        with _exclusive(self.root):
            return self._summary(*self._load())

    def run(self,propose,*,steps=128,seconds=None,stop=None):
        """Request more answers in the foreground. Place a STOP file in the folder to pause."""
        as_int(steps,"additional answers",0)
        require(seconds is None or number(seconds)>0,"Expected a positive time budget")
        start=time.monotonic()
        with _exclusive(self.root):
            results,head=self._load()
            for i in range(len(results),min(len(results)+steps,self.total)):
                if (self.root/"STOP").exists() or (stop is not None and stop()):break
                if seconds is not None and time.monotonic()-start>=seconds:break
                row,_,_=self._point(i)
                q=self._question(i,results[-1]if results else None)
                answer=_outcome(row,propose(loads(canonical(q))))
                self._check()
                item=dict(parent=head,index=i,question=digest(q),observation=answer)
                require(len(canonical(item))<=8<<20,"Training answer too large")
                head=digest(item)
                with publish_dir(self.root/"observations"/f"{i:09d}")as dest:
                    json_new(dest/"answer.json",dict(record=item,id=head))
                results.append(answer)
            return self._summary(results,head)

    def export(self,output):
        """Publish a complete, rechecked lesson set for separate downstream training."""
        report=self.report()
        require(report["complete"],"Complete all planned restarts before exporting lessons")
        return save_lessons(report,output)
