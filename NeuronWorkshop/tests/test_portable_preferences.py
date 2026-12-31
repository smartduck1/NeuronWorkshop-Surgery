import json,unittest,tempfile
from pathlib import Path
import numpy as np

from workshop_core import Project
from workshop_core.campaign import Campaign
from workshop_core.runners import Sequential
from wsp_tools.wsp_cloud_watchdogs import WatchdogHub,ensure_clean_gpu,SpeedGuard
from wsp_tools.wsp_dpo_bestofn_distill import pair_rows,best_of_n,stage_preferences,stage_npz


class Preferences(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.p=p=Path(temp.name)
        w=np.array([[.1,1],[0,0],[.01,-1],[-1,0]],np.float32)
        np.savez(p/"stock.npz",w=w,wt=w.T,b=np.array([0,0,.01,-1],np.float32))
        self.j=Project(p/"stock.npz",p/"edits")
        self.x=dict(features=[[1.,0.],[2.,1.]],chosen=[1,1],rejected=[0,0])
        self.val=dict(features=[[3.,0.],[2.,-1.]],chosen=[1,1],rejected=[0,0])
        self.settings=dict(anchors=[[0.,1.]],bias="b",max_norm=1.,rank=1)
    def test_success(self):
        outcome=stage_preferences(self.j,"w",self.x,self.val,**self.settings)
        self.assertEqual(outcome["rows"],[0,1])
        self.assertEqual(outcome["stored"]["gained"],[0])
        self.assertEqual(outcome["stored"]["lost"],[])
        self.assertLess(outcome["stored"]["validation"]["loss"],np.log(2))
        raw=self.j.read("w")
        new=self.j.read("w",outcome["revision"])
        np.testing.assert_array_equal(raw[2:],new[2:])
        np.testing.assert_array_equal(raw[:,1],new[:,1])
        np.savez(self.p/"data.npz",**self.x,**{k+"_val":v for k,v in self.val.items()},anchors=[[0.,1.]])
        rev=stage_npz(self.j,"wt",self.p/"data.npz",transpose=True,bias="b")["revision"]
        np.testing.assert_allclose(new,self.j.read("wt",rev).T)
    def test_failure(self):
        for v in [self.x,dict(self.val,features=[[-2.,0.],[1.,1.]]),
                  dict(self.val,chosen=[0,1]),dict(self.val,chosen=[1,12])]:
            with self.assertRaises(ValueError):
                stage_preferences(self.j,"w",self.x,v,**self.settings)
        with self.assertRaises(ValueError):
            stage_preferences(self.j,"w",self.x,self.val,anchors=np.eye(2))
        self.assertEqual(self.j.ledger.list(),[])
    def test_alternatives(self):
        def propose(x,previous,i,j):
            return dict(answer=("red","crimson","blue")[j%3],stop="stop")
        rows=best_of_n(dict(split="train",cases=[dict(id="a",input="color",accept=["red","crimson"])]),propose)
        labels=dict(red=0,crimson=1,blue=2)
        item=pair_rows(rows,{"a":[1,2]},encode=labels.__getitem__)
        self.assertEqual(item["rejected"].tolist(),[2])
        labels["blue"]=1
        with self.assertRaises(ValueError):pair_rows(rows,{"a":[1,2]},encode=labels.__getitem__)
    def test_budget(self):
        elapsed=[0.]
        hub=WatchdogHub(max_usd=1.,rate_per_hour=36.,reserve_seconds=10.,tail=2,clock=lambda:elapsed[0])
        first=hub.tick()
        elapsed[0]=80.
        second=hub.tick()
        self.assertEqual(second["parent"],first["id"])
        self.assertFalse(second["paused"])
        elapsed[0]=91.
        self.assertTrue(hub.tick()["paused"])
        self.assertIn("paused",hub.compact_key_line())
        self.assertEqual(len(hub.snapshot()["tail"]),2)
        snap=hub.flush_all(self.p/"log")
        self.assertEqual(json.loads((self.p/"log"/"telemetry.json").read_text()),snap)
        with self.assertRaises(ValueError):hub.feed_line('{"unknown":0}')
        other=WatchdogHub(max_grad_norm=5,min_free_mib=10,require_network=True)
        other.tick(dict(grad_norm=np.nan,free_mib=5,reachable=False))
        self.assertEqual(set(other.trip),{"invalid grad_norm","free_mib","reachable"})
        self.assertTrue(other.tick(dict(grad_norm=0,free_mib=100,reachable=True))["paused"])
    def test_guard(self):
        probe=lambda device:dict(available=True,free_mib=2048)
        self.assertTrue(ensure_clean_gpu(1024,probe=probe)["available"])
        with self.assertRaises(ValueError):ensure_clean_gpu(4096,probe=probe)
        check=SpeedGuard(25)
        for i,n in enumerate([0,50,1,2]):
            self.assertEqual(check.record(str(i),n,1)["alarm"],i==3)
    def test_pause(self):
        plan=dict(groups=[dict(name=str(i),edits=[dict(target="b",op="add",slice=[i],value=.42)])for i in (0,1)])
        sample=dict(split="validation",cases=[dict(id="x",input=[1,0],accept=[1])])
        study=Campaign(self.j,self.p/"study",plan,sample,Sequential([dict(weight="w",bias="b")]))
        values=iter((dict(alive=True),dict(alive=False)))
        hub=WatchdogHub(probe=lambda:next(values))
        report=hub.run(study,steps=5)
        self.assertEqual(report["search"]["completed"],1)
        self.assertEqual(report["search"]["reason"],"telemetry pause")
        resumed=WatchdogHub().run(study,steps=2)
        self.assertEqual(resumed["search"]["measured"],3)
