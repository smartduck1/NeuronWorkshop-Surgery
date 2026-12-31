from pathlib import Path
import tempfile
import unittest
import numpy as np
import json

from workshop_core import Project,evaluate
from workshop_core.teacher import refine,harvest,save_lessons,head_correction,stage_readout
from workshop_core.common import WorkshopError
from workshop_core.runners import Sequential


class Coaching(unittest.TestCase):
    def setUp(self):
        f=tempfile.TemporaryDirectory()
        self.addCleanup(f.cleanup)
        self.d=Path(f.name)
        self.features=np.eye(4)
        self.labels=np.array([1,2,0,0])
        self.w=np.array([[1,1,2,2],[0,0,0,0],[0,-1,-1,0]],dtype=np.float32)
        np.savez(self.d/"head.npz",proj=self.w,transpose=self.w.T,b=np.zeros(3,np.float32))
        self.j=Project(self.d/"head.npz",self.d/"changes")
        self.runner=Sequential([dict(weight="proj",bias="b")])
        self.panel=dict(split="train",batches=[1,3],cases=[
          dict(id=str(i),input=x.tolist(),accept=[int(y)])for i,(x,y)in enumerate(zip(self.features,self.labels))])

    def test_harvest_improved_revisions(self):
        r=stage_readout(self.j,"proj",self.features,self.labels,bias="b",anchors=self.features[2:])
        self.assertEqual(r["gains"],[0,1])
        self.assertEqual(r["protected_max_abs"],0.)
        result=harvest(self.j,["base",r["revision"]],self.panel,self.runner)
        self.assertEqual(len(result["pairs"]),2)
        self.assertEqual(result["observations"],4*2*2*2)
        self.assertEqual(result["review"],[])
        self.assertEqual(len(result["lessons"]),4)
        summary=save_lessons(result,self.d/"out")
        pairs=[json.loads(s)for s in (self.d/"out/pairs.jsonl").read_bytes().splitlines()]
        self.assertEqual(pairs,result["pairs"])
        self.assertEqual(len(summary["exclude"]),4)
        self.assertEqual(pairs[1]["chosen"],2)
        self.assertEqual(pairs[1]["rejected"],0)
        test=dict(self.panel,split="test",cases=[dict(c,input=(np.array(c["input"])*7).tolist())
                                                          for c in self.panel["cases"]])
        report=evaluate(self.j,r["revision"],test,self.runner)
        self.assertTrue(report["summary"]["eligible"])
        with self.assertRaisesRegex(WorkshopError,"training split"):
            harvest(self.j,[r["revision"]],test,self.runner)
        with self.assertRaisesRegex(WorkshopError,"already exists"):
            save_lessons(result,self.d/"out")

    def test_infeasible_and_transposed(self):
        w,info=head_correction(self.w,self.features,self.labels,anchors=self.features)
        self.assertEqual(info["blocked"],[0,1])
        np.testing.assert_array_equal(w,self.w)
        with self.assertRaises(WorkshopError):
            stage_readout(self.j,"proj",self.features,self.labels,anchors=self.features)
        self.assertFalse(self.j.ledger.list())
        a=stage_readout(self.j,"proj",self.features,self.labels)
        b=stage_readout(self.j,"transpose",self.features,self.labels,transpose=True)
        np.testing.assert_array_equal(self.j.read("proj",a["revision"]),
                                      self.j.read("transpose",b["revision"]).T)

    def test_feedback_and_rewrites(self):
        panel=dict(split="train",cases=[
            dict(id="code",input="square this number",grade="function",
                 accept=[[[[2],4],[[-3],9],[[7],49]]]),
            dict(id="bad",input="what?",grade="numeric",accept=[15])])
        def proposer(x,last,i,j):
            if i:
                self.assertEqual(set(last[0]),{"answer","correct","passed_parts"})
            if x=="what?":
                return dict(answer="15"if i<2 else "5",stop="length"if i<2 else "stop")
            value=("x + x","x*x","x**2")[i]
            return dict(answer="def f(x): return "+value,stop="stop")
        out=refine(panel,proposer,rounds=3)
        self.assertEqual(len(out["lessons"]),1)
        self.assertEqual(len(out["lessons"][0]["alternatives"]),2)
        self.assertEqual(len(out["pairs"]),1)
        self.assertIn("x + x",out["pairs"][0]["rejected"])
        self.assertEqual(out["review"][0]["id"],"bad")

    def test_singleton_and_unsafe_answers_ignored(self):
        task=dict(split="train",cases=[dict(id="t",input="square",grade="function",accept=[[[[7],49]]])])
        best=lambda x,prev,i,j:dict(answer="def f(x): return x*x" if i==1 and not j else
                                "def f(x):\n    import sys\n    return 49",stop="stop")
        self.assertFalse(refine(task,best)["lessons"])
        with self.assertRaisesRegex(WorkshopError,"minimum confirmations"):
            refine(task,best,minimum=1)

    def test_limits_and_protected_rounding(self):
        anchor=np.array([[1.,0,np.sqrt(2),.18]])
        with self.assertRaisesRegex(WorkshopError,"rounding"):
            stage_readout(self.j,"proj",self.features,self.labels,anchors=anchor,max_drift=0)
        with self.assertRaises(WorkshopError):
            head_correction(self.w,self.features,[-1,1,1,0])
        with self.assertRaises(WorkshopError):
            head_correction(self.w,self.features,self.labels,anchors=np.eye(5))
        with self.assertRaises(WorkshopError):
            head_correction(self.w,self.features,self.labels,step=2)
