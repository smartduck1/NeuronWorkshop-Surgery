"""Public retained entry points run on user models without host apps."""
from pathlib import Path
import tempfile
import unittest
import numpy as np

from workshop_core import Project
from workshop_core.common import WorkshopError,digest
from workshop_core.runners import Sequential,response
from workshop_core.campaign import training_keys
from wsp_tools.wsp_bench import challenge
from wsp_tools.wsp_live_surgery import LiveChain
from wsp_tools.wsp_native_ab import compare,collect


class Bench(unittest.TestCase):
    def setUp(self):
        d=tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root=Path(d.name)
        self.src=self.root/"w.npz"
        self.other=self.root/"alt.npz"
        np.savez(self.src,first=np.diag([1,.5]))
        np.savez(self.other,second=np.diag([1,1.5]))
        self.j=LiveChain.project(self.src,self.root/"study")
        self.left=Sequential([dict(weight="first")])
        self.right=Sequential([dict(weight="second")])
        self.panel=dict(batches=[1,2],repeats=2,cases=[dict(id="a",input=[1,1],accept=[1]),
            dict(id="b",input=[2,1],accept=[0])])

    def test_split_bank(self):
        used=set()
        for split in ("train","validation","test"):
            q=challenge(split=split)
            self.assertEqual(q,challenge(split=split))
            self.assertEqual(len(q["cases"]),46)
            codes=[x for x in q["cases"]if x["group"]=="code"]
            self.assertEqual(len(codes),4)
            self.assertTrue(all(len(v["accept"][0])>=8 for v in codes))
            new=training_keys(v["input"]for v in q["cases"])
            self.assertFalse(used.intersection(new))
            used.update(new)
        with self.assertRaises(WorkshopError):challenge(groups=["typo"])

    def test_reproducible_stress(self):
        q=challenge(split="test",difficulty=8,size=7,seed=90011)
        for case in q["cases"]:
            if case["group"]=="counting":
                import json
                values=json.loads("["+case["input"].split("[")[1].split("]")[0]+"]")
                self.assertEqual(case["accept"],[int((np.diff(values)>0).sum())])
        self.assertNotEqual(digest(q),digest(challenge()))

    def test_unrelated_models(self):
        data=compare(self.src,self.other,self.panel,self.left,self.right)
        score=data["summary"]
        self.assertEqual(score["gains"],["a"])
        self.assertEqual(score["losses"],[])
        self.assertFalse(score["eligible"])
        self.assertEqual(score,collect(data["panel"],data["left"],data["right"]))
        with self.assertRaises(WorkshopError):
            collect(dict(self.panel,repeats=4),data["left"],data["right"])

    def test_rewrite_and_unstable(self):
        class Text:
            def __init__(self,v):self.identity=str(v)
            def __call__(self,path,req):
                return response(req,[dict(id=x["id"],answer=self.identity if x["id"]=="a"else
                    ("X"if req["repeat"]else "Y"),stop="stop")for x in req["items"]])
        panel=dict(cases=[dict(id="a",input="first",accept=["1","one"]),
                          dict(id="b",input="second",accept=["X"])])
        result=compare(self.src,self.other,panel,Text("1"),Text("one"))["summary"]
        self.assertEqual(result["review"],["b"])
        self.assertEqual(result["rewrites"],["a"])
        self.assertEqual(result["gains"],[])

    def test_legacy_runtime_end_to_end(self):
        with LiveChain.open_runtime(self.j,runner=self.left)as runtime:
            self.assertEqual(runtime.ask([1,1]),0)
            rev=runtime.apply(dict(edits=[dict(target="first",op="add",value=1.,slice=[1,1])]))
            self.assertEqual(runtime.ask([1,1]),1)
            self.assertEqual(runtime.rollback(),"base")
            self.assertEqual(runtime.ask([1,1]),0)
            runtime.checkout(rev)
            report=runtime.evaluate(self.panel)
            result=runtime.finalize(self.root/"out",evidence=report)
            self.assertEqual(result["status"],"graded")
            self.assertEqual(LiveChain.density(self.j,rev,against="base")["changed"],1)
            self.assertEqual(LiveChain.save_branch(self.j,rev,self.root/"branch")["revision"],rev)
            self.assertEqual(runtime.verify()["revision"],rev)
        with self.assertRaises(WorkshopError):runtime.ask([1,1])
        with LiveChain.open_runtime(self.j,forward=lambda state,x:state["first"]@x)as runtime:
            runtime.checkout(rev)
            np.testing.assert_array_equal(runtime.ask([1,1]),[1,1.5])
