"""Independent end-to-end CPU exercise with disjoint training, repair and evaluation draws."""
from __future__ import annotations
import numpy as np
from .common import json_new, publish_dir, require, write_new
from .history import Project, undo, verify_bake
from .evaluation import evaluate, replay_check
from .runners import Sequential


def _data(folder):
    rng=np.random.default_rng(1701)
    def draw(n):
        x=rng.normal(size=(n,5))
        labels=(x@np.array([1.,-.8,.65,.4,-.2])>0).astype(np.int64)
        return x,labels
    def train(inputs,labels):
        return np.linalg.solve(inputs.T@inputs+0.01*np.eye(5),inputs.T@(2*labels-1))
    x,y=draw(24)
    more,target=draw(4096)
    start=train(x,y)
    better=train(more,target)
    test,gold=draw(96)
    b=np.array([[-.5],[.5]])
    w=(b@start[None,:]).astype("<f4")
    write_new(folder/"weights.bin",w.tobytes())
    json_new(folder/"example.wsp.json",dict(format="workshop.binary.v1",
        tensors={"classifier":dict(dtype="F32",shape=[2,5],file="weights.bin",offset=0)}))
    np.savez(folder/"training.npz",x=x,y=y)
    np.savez(folder/"repair.npz",x=more,y=target)
    np.savez(folder/"difference.npz",right=(better-start)[None,:],left=b,reverse=-2*start[None,:])
    for label,op in [("correction","right"),("negative-control","reverse")]:
        json_new(folder/(label+".json"),dict(label=label,edits=[dict(
            op="low_rank",target="classifier",A=dict(file="difference.npz",key=op),
            B=dict(file="difference.npz",key="left"))]))
    runner=dict(type="dense",layers=[dict(weight="classifier")],trace=True)
    json_new(folder/"runtime.json",runner)
    cases=[dict(id=f"case-{i:03d}",input=v.tolist(),accept=[int(t)],group=f"class-{t}")
           for i,(v,t)in enumerate(zip(test,gold))]
    panel=dict(version=1,cases=cases,repeats=2,batches=[1,8,32],split="test")
    json_new(folder/"cases.json",panel)
    return panel,Sequential(runner["layers"],trace=True)


def first_run(path):
    """Try two independent branches, finalize a passing edit and reverse it after reload."""
    with publish_dir(path) as folder:
        panel,runner=_data(folder)
        j=Project(folder/"example.wsp.json",folder/"history")
        summary={}
        for label in ("negative-control","correction"):
            rev=j.stage(folder/(label+".json"))
            report=evaluate(j,rev,panel,runner)
            json_new(folder/(label+"-evaluation.json"),report)
            scores=report["summary"]
            summary[label]=dict(revision=rev,baseline=scores["baseline"],candidate=scores["candidate"],
                        n=scores["questions"],gains=len(scores["gains"]),losses=len(scores["losses"]),
                        passed=scores["eligible"],passes=scores["passes_per_revision"])
        require(not summary["negative-control"]["passed"] and summary["negative-control"]["losses"],
                "Negative control did not trigger the guard")
        if scores["eligible"]:
            j.bake(rev,folder/"baked",evidence=report,replay=replay_check(report,runner))
            verify_bake(folder/"baked")
            summary["recovered_exactly"]=undo(folder/"baked",j.root,folder/"recovered")["exact_files"]
        json_new(folder/"summary.json",summary)
    return summary
