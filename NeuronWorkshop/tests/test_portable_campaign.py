"""The search may see validation labels, but never a final label before selection."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from workshop_core.campaign import Campaign,_exclusive,split_group,training_keys
from workshop_core import Project
from workshop_core.evaluation import replay_check
from workshop_core.common import WorkshopError
from workshop_core.runners import Sequential,response


class Searches(unittest.TestCase):
    def setUp(self):
        d=tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.path=Path(d.name)
        np.savez(self.path/"classifier.npz",kernel=np.array([[1]*4,[0]*4],np.float32))
        self.j=Project(self.path/"classifier.npz",self.path/"changes")
        self.folder=self.path/"run"
        def group(name,row):
            return dict(name=name,edits=[dict(op="add",target="kernel",slice=[1,None],value=row)])
        self.plan=dict(groups=[group("A",[2,0,2,0]),group("B",[0,2,0,2]),group("C",[0,0,-2,-2])],
                       goals=["1"],references=["100","010"])
        self.val=self.panel(1,"validation")
        self.test=self.panel(3,"test")
        self.runner=Sequential([dict(weight="kernel")],trace=True)

    def panel(self,scale,split):
        return dict(split=split,batches=[1,2],cases=[
            dict(id=str(i),input=(v*scale).tolist(),accept=[int(i<2)])for i,v in enumerate(np.eye(4))])

    def start(self):
        return Campaign(self.j,self.folder,self.plan,self.val,self.runner)

    def test_search_then_confirm(self):
        first=self.start()
        info=first.run(2)
        self.assertEqual(info["completed"],2)
        self.assertFalse(info["winner"])
        self.assertEqual(len(info["ranking"]),2)
        self.assertTrue(all(r["losses"]for r in info["ranking"]))
        with self.assertRaisesRegex(WorkshopError,"Freeze"):
            first.confirm(self.test)
        with self.assertRaisesRegex(WorkshopError,"No eligible"):
            first.freeze()
        (self.folder/"STOP").touch()
        self.assertEqual(first.run(4)["reason"],"stop requested")
        (self.folder/"STOP").unlink()
        study=Campaign.reopen(self.j,self.folder,self.runner)
        records=[]
        result=study.run(90,on_trial=records.append)
        self.assertEqual(result["measured"],7)
        self.assertEqual(result["completed"],5)
        self.assertTrue(any(type(x["source"])is dict for x in records))
        self.assertEqual(result["winner"]["gains"],["0","1"])
        self.assertEqual(result["winner"]["mask"],"111")
        changes=study.effects()
        self.assertEqual(changes[0]["losses"],["2"])
        self.assertEqual(changes[2]["gains"],["2","3"])
        winner=study.freeze()
        self.assertEqual(winner,study.freeze())
        self.assertEqual(study.run(21)["reason"],"frozen")
        with self.assertRaisesRegex(WorkshopError,"overlapping"):
            study.confirm(dict(self.val,split="test"))
        final=study.confirm(self.test)
        self.assertTrue(final["summary"]["eligible"])
        self.assertTrue(all(c["protect"] for c in final["payload"]["panel"]["cases"]))
        self.assertEqual(study.confirm(self.test),final)
        with self.assertRaisesRegex(WorkshopError,"already pinned"):
            study.confirm(self.panel(4,"test"))
        out=self.j.bake(winner["revision"],self.path/"out",evidence=final,
                       replay=replay_check(final,self.runner))
        self.assertEqual(out["status"],"graded")

    def test_reference_wins_on_final_set_remain_required(self):
        study=self.start()
        study.run(4)
        winner=study.freeze()
        self.test["cases"].append(dict(id="extra",input=[0,0,0,1.5],accept=[1]))
        final=study.confirm(self.test)
        self.assertEqual(final["summary"]["losses"],["extra"])
        self.assertFalse(final["summary"]["eligible"])
        with self.assertRaises(WorkshopError):
            self.j.bake(winner["revision"],self.path/"bad",evidence=final)
        self.assertFalse((self.path/"bad").exists())

    def test_training_and_validation_contamination(self):
        self.assertEqual(training_keys(["one   two","one two"]),training_keys(["one two"]))
        self.assertEqual(training_keys([[1.,0.]]),training_keys([[1,0]]))
        self.plan["exclude"]=training_keys([[1,0,0,0]])
        with self.assertRaisesRegex(WorkshopError,"overlap"):
            self.start()
        self.plan["exclude"]=training_keys([[3,0,0,0]])
        s=self.start()
        s.run(4)
        s.freeze()
        with self.assertRaisesRegex(WorkshopError,"overlapping"):
            s.confirm(self.test)

    def test_reject_mutated_control_inputs_or_records(self):
        s=self.start()
        with _exclusive(s.folder):
            with self.assertRaisesRegex(WorkshopError,"writer"):
                s.run(1)
        s.run(1)
        self.plan["seed"]=9
        with self.assertRaisesRegex(WorkshopError,"Search identity"):
            self.start()
        with self.assertRaisesRegex(WorkshopError,"Search identity"):
            Campaign.reopen(self.j,self.folder,Sequential([dict(weight="kernel")],trace=False))
        f=self.folder/"trials/000000000/evidence.json"
        x=json.loads(f.read_bytes())
        x["summary"]["losses"]=[]
        f.write_text(json.dumps(x))
        with self.assertRaisesRegex(WorkshopError,"grade differs"):
            s.run()

    def test_blocked_and_fast_stop(self):
        self.plan["limits"]=dict(changed=1)
        s=self.start()
        self.assertEqual(s.run(99,seconds=.00000001)["completed"],0)
        r=s.run(9)
        self.assertEqual(len(r["blocked"]),7)
        self.assertIsNone(r["winner"])
        self.assertFalse(self.j.ledger.list())
        self.assertEqual(s.effects(),[])

    def test_split_donor_and_source_pin(self):
        a=split_group(dict(name="slots",edits=[dict(target="kernel",op="scatter",indices=[[1,0],[1,2]],
               value=[2,2]),dict(target="kernel",op="scale",scale=3)]))
        self.assertEqual(len(a),3)
        self.assertEqual(a[1]["edits"][0]["indices"],[[1,2]])
        src=self.path/"sample.npy"
        np.save(src,np.array([2,0,2,0]))
        self.plan["groups"][0]["edits"][0]["value"]=dict(file="sample.npy")
        f=self.path/"config.json"
        f.write_text(json.dumps(self.plan))
        run=Campaign(self.j,self.folder,f,self.val,self.runner)
        run.run(2)
        np.save(src,np.array([2,0,2,1]))
        with self.assertRaisesRegex(WorkshopError,"source changed"):
            run.run(1)

    def test_subcases(self):
        class Check:
            identity="rows"
            def __call__(self,path,r):
                with np.load(path)as model:
                    col=model["kernel"][1]
                a=bool(col[0])
                return response(r,[dict(id=v["id"],answer=([1 if a else 0,0] if v["id"]=="0"else
                          [1 if col[1] else 0,1]),stop="stop")for v in r["items"]])
        self.val["cases"]=self.val["cases"][:2]
        for c in self.val["cases"]:
            c.update(accept=[[1,1]],grade="items")
        self.runner=Check()
        s=self.start()
        info=s.run(7)
        alt=next(r for r in info["ranking"]if r["mask"]=="010")
        self.assertEqual(alt["subcase_losses"],[["0",0]])
        self.assertFalse(alt["eligible"])
        self.assertTrue(info["winner"]["mask"].startswith("11"))
