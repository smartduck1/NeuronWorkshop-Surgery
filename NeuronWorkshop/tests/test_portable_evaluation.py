"""Tests where a grade or branch can easily be misinterpreted."""
from pathlib import Path
import json
import tempfile
import unittest
import sys
import numpy as np

from workshop_core import Project,evaluate
from workshop_core.common import WorkshopError,canonical,digest
from workshop_core.evaluation import check_evidence,replay_check,panel_spec
from workshop_core.runners import Sequential,Process,response


class Outcomes(unittest.TestCase):
    def setUp(self):
        d=tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.d=Path(d.name)
        np.savez(self.d/"x.npz",weight=np.array([[1,0],[0,0.5]],dtype="f4"))
        self.j=Project(self.d/"x.npz",self.d/"ws")
        self.rev=self.j.stage(dict(edits=[dict(target="weight",op="add",slice=[1,1],value=1)]))
        self.inputs=[[1,0],[1,1],[0,1]]
        self.panel=dict(cases=[dict(id=str(i),input=x,accept=[k]) for i,(x,k)in
                          enumerate(zip(self.inputs,[0,1,1]))],batches=[1,3])
        self.runner=Sequential([dict(weight="weight")],trace=True)

    def run_case(self,rev=None):
        return evaluate(self.j,rev or self.rev,self.panel,self.runner)

    def custom(self,answers,correct,**options):
        class Callback:
            identity="alternate"
            def __call__(self,path,req):
                self.assert_redacted(req)
                with np.load(path)as state:
                    k=int(state["weight"][1,1]>1)
                result=[]
                for row in req["items"]:
                    v=answers(k,int(row["id"]),req["batch_size"],req["repeat"])
                    result.append(dict(id=row["id"],stop="stop",answer=v))
                return response(req,result)
            @staticmethod
            def assert_redacted(req):
                if any(set(row)!={"id","input"}for row in req["items"]):
                    raise RuntimeError("Model can read labels")
        return evaluate(self.j,self.rev,dict(cases=[dict(id=str(i),input=x,accept=y,**options)
                   for i,(x,y) in enumerate(zip(self.inputs,correct))],batches=[1,len(correct)]),Callback())

    def test_graded_bake(self):
        q=self.run_case()
        self.assertTrue(q["summary"]["passed"])
        self.assertEqual(q["summary"]["passes_per_revision"],4)
        self.assertEqual(q["summary"]["gains"],["1"])
        self.assertEqual(q["summary"]["cases"][1]["change"]["first"],0)
        self.assertEqual(q["summary"]["cases"][1]["activation_changes"][0]["layer"],"0.weight")
        self.assertTrue(self.j.bake(self.rev,self.d/"success",evidence=q,
                         replay=replay_check(q,self.runner))["runtime_replay"])
        q["summary"]["gains"]=[]
        with self.assertRaises(WorkshopError):
            self.j.bake(self.rev,self.d/"tamper",evidence=q)

    def test_lineage_remembers_prior_gain(self):
        damage=self.j.stage(dict(edits=[dict(target="weight",op="add",slice=[1,1],value=-1)]),parent=self.rev)
        q=self.run_case(damage)
        self.assertEqual(q["summary"]["losses"],["1"])
        self.assertEqual(q["summary"]["chain"][-1]["first_losses"]["1"]["last_good"],self.rev)
        self.assertFalse(q["summary"]["passed"])
        self.assertEqual(q["summary"]["baseline"],q["summary"]["candidate"])
        with self.assertRaises(WorkshopError):
            self.j.bake(damage,self.d/"denied",evidence=q)
        with self.assertRaises(WorkshopError):
            self.j.bake(damage,self.d/"wrong",evidence=self.run_case())

    def test_rewording_and_drift(self):
        q=self.custom(lambda k,i,b,r:("right" if k!=r else "correct")if i==0
                       else "yes" if k else "no",[["right","correct"],["yes"]])
        self.assertTrue(q["summary"]["passed"])
        self.assertEqual(q["summary"]["rewrites"],["0"])
        q=self.custom(lambda k,i,b,r:"yes"if k and (not i or b==1)else "no",[["yes"],["yes"]])
        self.assertFalse(q["summary"]["passed"])
        self.assertEqual(q["summary"]["review"],["1"])

    def test_partial_and_numeric(self):
        q=self.custom(lambda k,i,b,r:([1,3] if not k else [0,2]) if not i else [k,1],
                                     [[[1,2]],[[1,1]]],grade="items")
        self.assertFalse(q["summary"]["passed"])
        self.assertEqual(q["summary"]["cases"][0]["subcase_losses"],[0])
        q=self.custom(lambda k,i,b,r:("10000000000000001"if k else "10000000000000000")if not i
                      else "1.2003" if k else "1.2 ml",[[10000000000000001],[1.2]],
                      grade="numeric",tolerance=.001)
        self.assertEqual(q["summary"]["gains"],["0","1"])

    def test_program_checks_use_outcomes_and_preserve_subcases(self):
        checks=[[[[[-5],25],[[0],0],[[8],64]]],[[[[-3],-2],[[1],2]]]]
        def candidates(k,i,b,r):
            expr=(("x+1" if k else "x") if i else ("x**2" if k and r else "x * x"))
            return "def f(x): return "+expr
        q=self.custom(candidates,checks,grade="function")
        self.assertTrue(q["summary"]["passed"])
        self.assertEqual(q["summary"]["gains"],["1"])
        q=self.custom(lambda k,i,b,r:"def f(x): return "+(("25"if not k else "0")if not i
                      else ("x+1"if k else "x")),checks,grade="function")
        self.assertEqual(q["summary"]["cases"][0]["subcase_losses"],[0])
        self.assertFalse(q["summary"]["passed"])
        q=self.custom(lambda k,i,b,r:"def f(x):\n    import os\n    return x*x"if not i
                      else candidates(k,i,b,r),checks,grade="function")
        self.assertEqual(q["summary"]["review"],["0"])
        self.assertFalse(q["summary"]["passed"])
        for bad in ([[[[1],1],[[1],1]]],[[1]],[[[[1],7],[[2,3],6]]]):
            with self.assertRaises(WorkshopError):
                panel_spec(dict(cases=[dict(id="a",input="x",grade="function",accept=bad)]))

    def test_processor_held_fixed(self):
        app=self.d/"fixed.py"
        app.write_text("print('{}')")
        callback=Process([sys.executable,"-I",str(app)])
        app.write_text("print('changed')")
        with self.assertRaisesRegex(WorkshopError,"runtime changed"):
            callback(self.d/"x.npz",dict(items=[]))

    def test_unknown_and_damaged_process(self):
        class Unknown:
            identity="badstop"
            def __call__(self,path,req):
                return response(req,[dict(id=r["id"],answer="yes",stop="length")for r in req["items"]])
        q=evaluate(self.j,self.rev,self.panel,Unknown())
        self.assertEqual(len(q["summary"]["review"]),3)
        with self.assertRaises(WorkshopError):
            evaluate(self.j,self.rev,self.panel,Process([sys.executable,"-c","print('{}')"]))
        with self.assertRaises(WorkshopError):
            evaluate(self.j,self.rev,self.panel,Process([sys.executable,"-c","raise SystemExit(7)"]))

    def test_invalid_panel(self):
        for fields in [dict(repeats=1),dict(batches=[1,1]),dict(batches=[0]),
                       dict(cases=self.panel["cases"]*2),dict(min_gains=-1),dict(extra=True)]:
            with self.assertRaises(WorkshopError):
                panel_spec(self.panel|fields)

    def test_validation_is_not_final(self):
        self.panel["split"]="validation"
        q=self.run_case()
        self.assertTrue(q["summary"]["passed"])
        self.assertFalse(q["summary"]["eligible"])
        with self.assertRaises(WorkshopError):
            self.j.bake(self.rev,self.d/"no",evidence=q)

    def test_json_process_protocol(self):
        app=self.d/"standalone.py"
        app.write_text("""import sys,json,numpy as np
data=json.load(sys.stdin)
x=data["request"]
with np.load(data["model"],allow_pickle=False)as f:
 rows=[{"id":r["id"],"answer":int(np.argmax(f["weight"] @ r["input"])),"stop":"stop"}for r in x["items"]]
print(json.dumps(dict(protocol="workshop.responses.v1",request=data["request_id"],rows=rows)))
""")
        q=evaluate(self.j,self.rev,self.panel|dict(batches=[3]),Process([sys.executable,"-I",str(app)]))
        self.assertTrue(q["summary"]["eligible"])
