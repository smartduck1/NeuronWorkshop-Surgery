"""Behavioral deployment signatures and conservative decoding of incomplete grades."""
from __future__ import annotations

from itertools import combinations,product
from pathlib import Path
from tempfile import TemporaryDirectory
import random
import unittest

import numpy as np

from workshop_core import Project
from workshop_core.evaluation import evaluate
from workshop_core.runners import Sequential
from workshop_lab.storage.fingerprint import design,diagnose,identify
from workshop_lab.storage.replay import EvidenceTable
from wsp_tools.wsp_live_surgery import LiveChain


class Signature(unittest.TestCase):
    def test_missed_competitor(self):
        data=design(list("abcde"),dict(old="00000",new="11111"),errors=2)
        for observed in ("0????","01???","00???"):
            result=diagnose(data,observed)
            self.assertIsNone(result["match"])
            self.assertEqual(result["possible"],["new","old"])
            self.assertIn(result["next_case"],"abcde")
        self.assertEqual(diagnose(data,"000??")["match"],"old")
        with self.assertRaises(ValueError):diagnose(dict(data,minimum_distance=8),"01100")
        with self.assertRaises(ValueError):design(["x","x"],dict(a="00",b="11"))
        with self.assertRaises(ValueError):design(list("abcde"),data["codes"],errors=2,erasures=1)
        with self.assertRaises(ValueError):design(list("abcde"),data["codes"],errors=-1)
        with self.assertRaises(ValueError):diagnose(data,"10!!?")

    def test_exhaustive_correction(self):
        data=design(list("abcdefgh"),dict(a="00000000",b="11110000",c="00001111",d="11111111"),
                    errors=1,erasures=1)
        for bits in map("".join,product("01?",repeat=len(data["ids"]))):
            possible=[k for k,c in data["codes"].items()
                      if sum(v not in ("?",b) for v,b in zip(bits,c))<=1]
            result=diagnose(data,bits)
            self.assertEqual(result["possible"],possible)
            self.assertEqual(result["match"],possible[0]if len(possible)==1 else None)
            if bits.count("?")<=1 and possible:self.assertTrue(result["guaranteed"])

    def test_minimum_against_subsets(self):
        rng=random.Random(208)
        for errors,gaps in ((0,0),(0,1),(1,0)):
            target=2*errors+gaps+1
            for _ in range(55):
                n=rng.randint(4,9)
                ids=[str(i) for i in range(n)]
                codes={f"model{k}":"".join(rng.choices("01",k=n))for k in range(rng.randint(2,5))}
                exact=next((size for size in range(1,n+1)for subset in combinations(range(n),size)
                      if all(sum(x[i]!=y[i]for i in subset)>=target
                             for x,y in combinations(codes.values(),2))),None)
                if exact is None:
                    with self.assertRaises(ValueError):
                        design(ids,codes,errors=errors,erasures=gaps)
                else:
                    d=design(ids,codes,errors=errors,erasures=gaps)
                    self.assertTrue(d["optimal"])
                    self.assertEqual(len(d["ids"]),exact)
                    quick=design(ids,codes,errors=errors,erasures=gaps,nodes=0)
                    self.assertLessEqual(quick["lower_bound"],exact)
                    self.assertGreaterEqual(len(quick["ids"]),exact)
                    if quick["optimal"]:self.assertEqual(len(quick["ids"]),exact)

    def test_real_history_and_changed_batch(self):
        with TemporaryDirectory()as t:
            path=Path(t)
            np.savez(path/"old.npz",weight=np.array([[1,-1],[-1,1]],dtype="f"))
            project=Project(path/"old.npz",path/"history")
            rev=project.stage(dict(edits=[dict(op="add",target="weight",slice=[1,0],value=4.)]))
            panel=dict(split="validation",batches=[1,3],repeats=3,
                       cases=[dict(id=str(k),input=x,accept=[1])for k,x in enumerate(
                           [[1,0],[0,1],[0,2],[1,2],[-2,0],[2,0],[4,2]])])
            r=Sequential([dict(weight="weight")])
            rep=evaluate(project,rev,panel,r)
            table=EvidenceTable(project,rep)
            compact=LiveChain.signature(project,rep,runner=r)
            self.assertEqual(compact["probe_size"],3)
            self.assertEqual(len(compact["ids"]),1)
            self.assertTrue(compact["optimal"]and compact["verified"])
            self.assertEqual(LiveChain.identify(project,compact,r)["match"],"base")
            self.assertEqual(identify(project,compact,r,revision=rev)["match"],rev)
            with self.assertRaises(ValueError):identify(project,table.signature(),r)
            with self.assertRaises(ValueError):table.signature(revisions=["base","base"])
            with self.assertRaises(ValueError):
                EvidenceTable(project,evaluate(project,rev,dict(panel,split="test"),r)).signature()
            with self.assertRaises(ValueError):
                table.signature(runner=Sequential([dict(weight="weight",activation="relu")]))
