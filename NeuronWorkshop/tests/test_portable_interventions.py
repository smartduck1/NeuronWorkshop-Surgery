"""Verify full and sparse validation contrasts, recovered wins and matched traces."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from workshop_core import Project
from workshop_core.common import WorkshopError
from workshop_core.interventions import effects
from workshop_core.campaign import Campaign
from workshop_core.runners import Sequential
from wsp_tools.wsp_live_surgery import LiveChain

class Design(unittest.TestCase):
    def test_complementarity_and_cancellation(self):
        for both,total,curvature,effects_ab in [(1,1,1,[.5,.5]),(0,0,-2,[0.,0.])]:
            result=effects(["A","B"],{"00":0,"01":1-both,"10":1-both,"11":both})
            self.assertEqual(result["complete"],True)
            self.assertEqual(result["change"],total)
            self.assertEqual([r["allocation"]for r in result["groups"]],effects_ab)
            self.assertEqual(result["interactions"][0]["allocation"],curvature)
            self.assertEqual(result["groups"][0]["reversal"],not bool(both))

    def test_incomplete_does_not_invent(self):
        summary=effects(["A","B"],{"00":0,"10":1,"11":1})
        self.assertFalse(summary["complete"])
        self.assertIsNone(summary["groups"][1]["allocation"])
        self.assertEqual(summary["interactions"],[])
        self.assertEqual(summary["groups"][0]["examples"],[dict(off="00",on="10",delta=1)])
        self.assertEqual(effects(["a","b"],{"01":1},max_pair_work=0)["pairs_skipped"],"pair budget")
        for x in [{"2":0},{"1":float("nan")},{"00":2}]:
            with self.assertRaises(WorkshopError):effects(["a"],x)

    def test_random_reconciliation(self):
        import itertools
        rng=np.random.default_rng(831)
        for n in range(1,6):
            names=list("abcdef")[:n]
            v={format(i,f"0{n}b"):float(rng.normal()) for i in range(1<<n)}
            shares=effects(names,v)["groups"]
            paths=[]
            for seq in itertools.permutations(range(n)):
                value=[0.]*n
                m=["0"]*n
                for pos in seq:
                    prev=v["".join(m)]
                    m[pos]="1"
                    value[pos]=v["".join(m)]-prev
                paths.append(value)
            np.testing.assert_allclose([r["allocation"]for r in shares],np.mean(paths,axis=0),atol=1.e-10)


class MatchedStudy(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root=Path(tmp.name)
        self.root=root
        np.savez(root/"new.npz",w=np.array([[1,1,1,1],[0,0,0,0]],np.float32))
        self.job=Project(root/"new.npz",root/"changes")
        self.panel=dict(split="validation",batches=[1,2],repeats=3,cases=[
            dict(id=str(i),input=x.tolist(),accept=[int(i<2)])for i,x in enumerate(np.eye(4))])
        self.plan=dict(groups=[dict(name=k,edits=[dict(op="add",target="w",slice=[1,None],value=delta)])
                       for k,delta in (("A",[2,0,2,0]),("B",[0,2,0,2]),("C",[0,0,-2,-2]))],
                       references=["100","010"])
        self.runner=Sequential([dict(weight="w")],trace=True)
        self.study=Campaign(self.job,root/"study",self.plan,self.panel,self.runner)

    def test_pair_trace_and_repair_does_not_run_again(self):
        self.study.run(7)
        from unittest.mock import patch
        with patch.object(Sequential,"__call__",side_effect=AssertionError("unexpected inference")):
            analysis=LiveChain.diagnose(self.study,"2",focus="110")
        self.assertTrue(analysis["complete"])
        self.assertEqual(analysis["trace"]["switches"],["A","B"])
        self.assertEqual(len(analysis["trace"]["observations"]),6)
        first=analysis["trace"]["observations"][0]
        self.assertEqual(first["before"],True)
        self.assertEqual(first["after"],False)
        self.assertTrue(first["activations"])
        self.assertEqual(analysis["options"][0]["switches"],["C"])
        self.assertEqual(analysis["options"][0]["mask"],"111")
        self.assertEqual(analysis["options"][0]["added"],["2","3"])
        self.assertEqual(self.study.diagnose("2",against="110",focus="111")["trace"]["switches"],["C"])
        self.assertFalse((self.study.folder/"selection").exists())

    def test_insist_on_matching_records(self):
        self.study.run(2)
        d=self.study.diagnose("1",focus="100")
        self.assertFalse(d["complete"])
        for option in [dict(focus="111"),dict(part=1),dict(metric=True)]:
            with self.assertRaises(WorkshopError):self.study.diagnose("2",**option)
        with self.assertRaises(WorkshopError):self.study.diagnose("unobserved")
        file=self.study.folder/"trials/000000000/evidence.json"
        file.write_bytes(file.read_bytes().replace(b'"validation"',b'"test"'))
        with self.assertRaises(WorkshopError):self.study.diagnose("1")

    def test_individual_checks_and_quality(self):
        runner=Sequential([dict(weight="w")],task="values",trace=True)
        self.panel["cases"]=[
            dict(id="items",input=[1,0,0,0],grade="items",accept=[[1.,2.]]),
            dict(id="error",input=[0,1,0,0],grade="max_abs",accept=[[1.,2.]],tolerance=.5)]
        study=Campaign(self.job,self.root/"vector",self.plan,self.panel,runner)
        study.run(7)
        d=study.diagnose("items",part=1,focus="100")
        self.assertEqual(d["groups"][0]["allocation"],1.)
        d=study.diagnose("error",metric=True,focus="010")
        self.assertEqual(d["groups"][1]["allocation"],2.)
