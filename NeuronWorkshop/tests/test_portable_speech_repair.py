"""Frame-level correction on a freshly constructed classifier with independent input groups."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from workshop_core import Project,evaluate
from workshop_core.common import WorkshopError
from workshop_core.runners import Sequential
from workshop_core.partition import clusters
from wsp_tools.wsp_live_surgery import LiveChain
from wsp_tools.tolkio_pulse_audit import compute_roc_auc,eval_punct_split,volume_panel


class Repair(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.recording=self.root/"signals"
        np.savez(self.root/"cls.npz",matrix=np.array([[2.,1.,-1.],[0.,-1.,1.]],np.float32))
        self.j=Project(self.root/"cls.npz",self.root/"history")
        self.runner=Sequential([dict(weight="matrix")],trace=True)
        self.cases=[dict(id=str(i),input=list(row),split="fit" if i<4 else "check",
                       families=["session "+str(i)])for i,row in enumerate([
                        [1,0,0],[0,1,0],[0,0,1],[.9,.1,0],
                        [1,.1,.1],[0,2,0],[0,0,2],[1,-.1,.02]])]
        self.labels={str(k):answer for k,answer in enumerate([1,0,1,1,1,0,1,1])}
        self.settings=dict(target="matrix",layer="@input",labels=self.labels,protect=["1","2","6"])
        self.plan=dict(cases=self.cases,layers=["@input"],batches=[1,3])

    def test_repair_and_full_pipeline(self):
        LiveChain.signals(self.j,"base",self.plan,self.runner,self.recording)
        info=LiveChain.repair_head(self.j,self.recording,**self.settings)
        self.assertEqual(info["max_drift"],0.)
        self.assertEqual(info["fit_gains"],["0","3"])
        self.assertEqual(info["check_gains"],["4","7"])
        np.testing.assert_array_equal(self.j.read("matrix")[:,1:],self.j.read("matrix",info["revision"])[:,1:])
        panel=dict(split="test",cases=[dict(id="fresh",input=[1.1,.02,.01],accept=[1],families=["new"])])
        report=evaluate(self.j,info["revision"],panel,self.runner)
        self.assertTrue(report["summary"]["eligible"])
        panel["cases"][0]["families"]=["session 5"]
        with self.assertRaisesRegex(WorkshopError,"overlap"):
            evaluate(self.j,info["revision"],panel,self.runner)

    def test_conflict_and_source_isolation(self):
        self.cases[7]["families"]=["session 3"]
        with self.assertRaisesRegex(WorkshopError,"source family"):
            LiveChain.signals(self.j,"base",self.plan,self.runner,self.recording)
        self.cases[7]["families"]=["session 7"]
        LiveChain.signals(self.j,"base",self.plan,self.runner,self.recording)
        self.labels["7"]=0
        with self.assertRaisesRegex(WorkshopError,"regressed"):
            LiveChain.repair_head(self.j,self.recording,**self.settings)
        self.assertEqual(len(self.j.ledger.list()),0)

    def test_roc_ties_volume_and_grouping(self):
        self.assertEqual(compute_roc_auc([.5,.5],[.5,.5]),.5)
        r=eval_punct_split([.6,.7],[.2,.5],.5)
        self.assertEqual((r["auc"],r["true_positive"],r["false_positive"]),(1.,2,1))
        panel=volume_panel(dict(cases=[dict(id="x",input=dict(asset="a.wav",sha256="a"*64),
                 accept=["test"],grade="wer",tolerance=.2)]),[-10,-3,0.])
        self.assertEqual(len(panel["cases"]),3)
        self.assertEqual(len(clusters(panel)),1)
