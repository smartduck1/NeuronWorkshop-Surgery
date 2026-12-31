"""Compare every three-switch interval to an independent ordering oracle."""
from itertools import product,permutations
from fractions import Fraction
import unittest, tempfile, math
from pathlib import Path
import numpy as np

from workshop_lab.evidence import bounds,cube,repair,lineage,sentinels
from workshop_core.credit import binary_bounds,next_tests,priority
from workshop_core import Project
from workshop_core.campaign import Campaign
from workshop_core.runners import Sequential
from wsp_tools.wsp_live_surgery import LiveChain


class Partial(unittest.TestCase):
    def test_exhaustive(self):
        names=["x","y","z"]
        axes=[1,2,4]
        reference={}
        for y in product((0,1),repeat=8):
            sums=[0]*3
            for path in permutations(range(3)):
                a=0
                for i in path:
                    b=a|axes[i]
                    sums[i]+=y[b]-y[a]
                    a=b
            pairs=sums+[sums[0]-sums[1],sums[1]-sums[2]]
            small={cube.label(mask,names)for mask in range(1,8)if y[mask]!=y[0]and
                   not any(j&mask==j and y[j]!=y[0]for j in range(mask))}
            reference[y]=(pairs,small)
            complete=cube.effects(y,names)
            self.assertEqual(small,set(complete["minimal"]))
            np.testing.assert_allclose(list(complete["shapley"].values()),np.array(sums)/6,atol=1.e-12)
        for vec in product((0,1,None),repeat=8):
            partial={cube.word(i,3):v for i,v in enumerate(vec)if v is not None}
            r=binary_bounds(names,partial,contrasts=[["x","y"],["y","z"]])
            possibilities=[reference[v]for v in product(*[(0,1)if z is None else (z,) for z in vec])]
            for j,a in enumerate(r["groups"]+r["contrasts"]):
                den=int(a["units"])
                self.assertEqual(6*int(a["low_units"]),min(x[j] for x,_ in possibilities)*den)
                self.assertEqual(6*int(a["high_units"]),max(x[j] for x,_ in possibilities)*den)
            b=bounds.bounds(vec,names)
            self.assertEqual(set.intersection(*(q for _,q in possibilities)),set(b["always_minimal"]))
            self.assertEqual(set.union(*(q for _,q in possibilities)),set(b["possible_minimal"]))
            self.assertEqual(b["completions"],len(possibilities))
    def test_rare_cases(self):
        n=4096
        result=LiveChain.credit_bounds([str(i) for i in range(n)],{"0"*n:0,"1"*n:1})
        self.assertEqual(len(result["groups"]),n)
        self.assertEqual(result["groups"][0]["direction"],"unresolved")
        self.assertEqual(result["groups"][0]["low"],-1+2/n)
        self.assertEqual(result["groups"][-1]["high"],1)
        self.assertEqual(int(result["unmeasured"]),2**n-2)
        self.assertEqual(binary_bounds(["one"],{})["groups"][0]["low"],-1.)
        for levels in ({"0":2},{"1":.5},{"a":0},{"00":1}):
            with self.assertRaises(ValueError):binary_bounds(["q"],levels)
    def test_priority_guarantees(self):
        for n in range(1,7):
            labels=list("abcdef")[:n]
            pool=[cube.word(m,n)for m in range(1<<n)]
            seen={p:i%2 for i,p in enumerate(pool)if i%3==0}
            plan=priority(labels,seen,limit=128)
            rank=next_tests(labels,seen,pool,limit=128)
            self.assertEqual([v["width_reduction"]for v in plan],[v["width_reduction"]for v in rank])
            def width(values):
                return sum(Fraction(int(x["high_units"])-int(x["low_units"]),int(x["units"]))
                           for x in binary_bounds(labels,values)["groups"])
            start=width(seen)
            for item in plan:
                expect=Fraction(int(item["numerator"]),int(item["denominator"]))
                for v in (0,1):
                    self.assertEqual(start-width(dict(seen,**{item["mask"]:v})),expect)
        with self.assertRaises(ValueError):next_tests(["a"],{},["1"],focus=["b"])
    def test_experiment(self):
        items=[dict(id=str(i))for i in range(4)]
        def trial(m):
            return {r["id"]:dict(answer=str(m),ok=int(bool(m&1<<i)))for i,r in enumerate(items)}
        runs={str(k):trial(k)for k in range(16)}
        runs.update(null=trial(0),full=trial(15))
        exp=cube.report(items,runs)
        self.assertTrue(exp["control_clean"])
        self.assertEqual(exp["frontier"],[15])
        self.assertEqual(set(exp["aggregate"]["shapley"].values()),{1.})
        self.assertEqual(cube.masks(10),[0,2,8,10])
        cut=sentinels.design(exp,required=["1"])
        self.assertEqual(cut["observed_signs"],32)
        self.assertEqual(cut["selected"],["0","1","2","3"])
        self.assertFalse(cut["indistinguishable"])
        self.assertEqual(len(lineage.active_edges(4)),32)
        self.assertEqual(lineage.parents("full",width=4),["15"])
        self.assertEqual(lineage.parents("null",width=4),["0"])
        self.assertEqual(lineage.active_edges(4,present=[0,4,1,2,15]),[("0","1"),("0","2"),("0","4")])
        runs["null"]["0"]["ok"]=1
        noisy=cube.report(items,runs)
        with self.assertRaises(ValueError):sentinels.design(noisy)
    def test_minimum_repair_path(self):
        table=[set(cube.masks(i))for i in range(16)]
        result=repair.path(table,1,15,{1})
        self.assertEqual(len(result),4)
        self.assertTrue(all(1 in table[i]for i in result))
        self.assertEqual(len(repair.edges(table,result)),3)
        self.assertIsNone(repair.path(table,0,15,{1}))
        self.assertEqual(len(repair.trace(table,2)),math.factorial(4))
        self.assertEqual(repair.fit(table,{15}),[15])
        table[15].remove(1)
        self.assertEqual(repair.conflict(table,{1,15,2}),[1,15])
        with self.assertRaises(ValueError):repair.edges(table,[0,15])
    def test_campaign_credit(self):
        with tempfile.TemporaryDirectory()as t:
            p=Path(t)
            np.savez(p/"c.npz",w=np.array([[1.]*4,[0.]*4],np.float32))
            project=Project(p/"c.npz",p/"h")
            panel=dict(split="validation",cases=[dict(id=str(i),input=x.tolist(),accept=[1])
                          for i,x in enumerate(np.eye(4))])
            groups=[dict(name=k,edits=[dict(op="add",target="w",slice=[1,i],value=2.)])
                         for i,k in enumerate("ABCD")]
            runner=Sequential([dict(weight="w")])
            campaign=Campaign(project,p/"run",dict(groups=groups),panel,runner)
            with self.assertRaises(ValueError):campaign.run(1,strategy="broken")
            r=campaign.run(5,strategy="credit")
            self.assertEqual(r["measured"],5)
            report=campaign.diagnose("1",focus="1111")
            self.assertFalse(report["complete"])
            self.assertIn("bounds",report["groups"][0])
            target=report["next_credit"][0]["mask"]
            added=[]
            campaign.run(1,strategy="credit",on_trial=added.append)
            self.assertEqual(added[0]["mask"],target)
            self.assertEqual(added[0]["source"]["strategy"],"credit")
            self.assertEqual(campaign.run(20,strategy="credit")["measured"],15)
            full=campaign.diagnose("1")
            self.assertTrue(full["complete"])
            self.assertEqual(full["next_credit"],[])
            self.assertTrue(all(r["bounds"]["exact"]for r in full["groups"]))
            self.assertEqual([r["allocation"]for r in full["groups"]],[0.,1.,0.,0.])
