"""The replay covers blocked subchecks, one failing schedule and repeated losses."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest import TestCase

import numpy as np

from workshop_core import Project,evaluate
from workshop_core.chain import trace_report,document
from workshop_core.runners import response
from workshop_core.studio import Studio
from wsp_tools.wsp_live_surgery import LiveChain,dispatch


class Runner:
    identity="local adversarial replay"
    def __call__(self,path,request):
        step=int(np.load(path)[0])
        trial=request["repeat"]
        width=request["batch_size"]
        rows=[]
        for case in request["items"]:
            key=case["id"]
            row=dict(id=key,stop="stop")
            if key=="variable":
                fails=step in [1,3]and trial==1 and width==2
                row.update(answer="3"if fails else "4",tokens=[10,3 if fails else 4],
                    pieces=["answer","3"if fails else "4"],trace=[dict(layer="input",values=[1.]),
                     dict(layer="readout",values=[3. if fails else 4.])])
            if key=="partial":row["answer"]=[0 if step==1 else 1,9]
            if key=="metric":row["answer"]=[.01 if step==1 else .03]
            if key=="rewrite":row["answer"]="yes" if step==0 else "accepted"
            if key=="new":row["answer"]="ok"if step else "?"
            if key=="unsafe</script>":row["answer"]="</script><img src=x onerror=alert(1)>"
            rows.append(row)
        return response(request,rows)


def build(d):
    p=d/"weights.npy"
    np.save(p,np.zeros(10,"f"))
    j=Project(p,d/"changes")
    ids=["base"]
    for k in range(3):
        ids.append(j.stage({"edits":[dict(target="array",op="add",slice=[0],value=1.)],
                       "label":["First graft","Rewire paths","Adjust strength"][k]},parent=ids[-1]))
    panel=dict(batches=[1,2],repeats=2,split="validation",cases=[
        dict(id="variable",input="private input",group="arithmetic",accept=["4"]),
        dict(id="partial",input="code",group="code",grade="items",accept=[[1,2]]),
        dict(id="metric",input="score",group="signal",grade="mae",accept=[[0.]],tolerance=.05,max_drift=.005),
        dict(id="rewrite",input="confirm",accept=["yes","accepted"]),
        dict(id="new",input="learn",accept=["ok"]),
        dict(id="unsafe</script>",input="html",accept=["</script><img src=x onerror=alert(1)>"])])
    evidence=evaluate(j,ids[-1],panel,Runner())
    return j,ids,evidence


class Branches(TestCase):
    def setUp(self):
        td=tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.d=Path(td.name)
        self.j,self.ids,self.raw=build(self.d)

    def test_observed_loss_appears_only_on_last_replay(self):
        d=LiveChain.replay_branch(self.raw,history=self.j.ledger,case="variable")
        self.assertEqual(d["passes"],4)
        self.assertFalse(d["eligible"])
        self.assertEqual(d["counts"],{"loss":1})
        q=d["cases"][0]
        self.assertEqual(q["first_loss"],1)
        self.assertEqual([(e["first"],e["recovered"])for e in q["episodes"]],[(1,2),(3,None)])
        self.assertEqual([s["correct"]for s in q["steps"]],[4,3,4,3])
        self.assertEqual(d["nodes"][2]["recovered"],["variable"])
        self.assertEqual(d["nodes"][3]["changes"][0]["name"],"array")
        self.assertEqual(d["nodes"][1]["label"],"First graft")
        r=q["steps"][1]["passes"][-1]
        self.assertEqual((r["batch"],r["repeat"],r["ok"]),(2,1,False))
        self.assertEqual(r["first_difference"],1)
        self.assertEqual(r["unit"],"token")
        self.assertEqual(r["first_changed_layer"]["layer"],"readout")
        self.assertTrue(q["review"])
        self.assertNotIn("left",r)
        self.assertNotIn("input",q)
        self.assertNotIn("answer",r)

    def test_correct_rewrite_drift_and_subchecks(self):
        d=trace_report(self.raw,history=self.j.root,include_answers=True)
        by={q["id"]:q for q in d["cases"]}
        self.assertEqual(by["partial"]["steps"][1]["failed_checks"],[0])
        self.assertEqual(by["partial"]["steps"][1]["issues"],["subcheck"])
        self.assertEqual(by["partial"]["outcome"],"recovered")
        self.assertEqual(by["metric"]["steps"][2]["issues"],["drift"])
        self.assertEqual(by["metric"]["steps"][2]["status"],"correct")
        self.assertEqual(by["metric"]["outcome"],"loss")
        self.assertEqual(by["rewrite"]["outcome"],"rewrite")
        self.assertEqual(by["new"]["outcome"],"gain")
        show=by["rewrite"]["steps"][1]["passes"][0]
        self.assertTrue(show["rewrite"])
        self.assertEqual(show["unit"],"JSON byte")
        self.assertEqual(show["answer"],"accepted")
        self.assertEqual(by["variable"]["steps"][1]["passes"][-1]["left"]["piece"],"4")
        raw=document(d)
        self.assertNotIn("unsafe</script>",raw)
        self.assertNotIn("<img src=x",raw)
        self.assertIn("private input",raw)
        self.assertNotIn("private input",document(trace_report(self.raw)))

    def test_tamper_or_wrong_history_does_not_generate_report(self):
        damaged=copy.deepcopy(self.raw)
        damaged["summary"]["candidate"]+=1
        with self.assertRaisesRegex(ValueError,"grade"):trace_report(damaged)
        with self.assertRaises(ValueError):trace_report(self.raw,case="unknown")
        alt=self.d/"alt.npy"
        np.save(alt,np.arange(8,dtype="f"))
        other=Project(alt,self.d/"different")
        with self.assertRaisesRegex(ValueError,"another"):trace_report(self.raw,history=other.root)

    def test_dispatch_and_saving(self):
        self.assertIsNone(dispatch("a-model",["--unrelated"]))
        p=self.d/"observations.json"
        p.write_text(json.dumps(self.raw))
        out=self.d/"record.html"
        info=self.d/"record.json"
        args=["--chain","pinpoint","--file",str(p),"--history",str(self.j.root),
              "--id","variable","--html",str(out),"--json",str(info)]
        result=dispatch(None,args)
        self.assertEqual(result["counts"],{"loss":1})
        self.assertTrue(out.is_file())
        self.assertEqual(len(json.loads(info.read_text())["cases"]),1)
        with self.assertRaises(ValueError):dispatch(None,args)
        for name in ["chain","--chain"]:
            script=Path(__file__).resolve().parents[1]/"workshop.py"
            run=subprocess.run([sys.executable,"-B","-I",script,name,"verify","--file",p],capture_output=True,text=True)
            self.assertEqual(run.returncode,0,run.stderr)
            self.assertEqual(json.loads(run.stdout)["passes"],4)

    def test_studio_saved_branch_and_fresh_cli_run(self):
        s=Studio(self.d/"ui")
        setup=s.run(dict(action="create",project="Trial",kind="example"))
        q=s.run(dict(action="open",project="Trial"))
        idx=q["results"][0]["name"]
        report=s.run(dict(action="evidence",project="Trial",report=idx))
        key=report["cases"][0]["id"]
        data=s.run(dict(action="chain",project="Trial",report=idx,case=key))
        self.assertEqual(data["evidence_id"],report["id"])
        self.assertTrue(data["included_answers"])
        self.assertEqual(data["cases"][0]["id"],key)
        root=Path(q["folder"])
        model=root/"sample"/"example.wsp.json"
        out=self.d/"native"
        result=dispatch(model,["--chain","compare",str(root/"history"),setup["revision"],
            str(root/"sample/cases.json"),"--runner",str(root/"sample/runtime.json"),"--out",str(out)])
        self.assertEqual(set(p.name for p in out.iterdir()),{"evidence.json","trace.json","trace.html"})
        self.assertEqual(result["questions"],96)
        data=trace_report(out/"evidence.json")
        self.assertTrue(data["eligible"])
