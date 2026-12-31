"""Shared-computation forecasts, independent forward checks and reservation boundaries."""
from pathlib import Path
import math
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from workshop_core import Project
from workshop_core import partition
from workshop_core.path_sweep import predict,screen
from wsp_tools.wsp_live_surgery import LiveChain


class Shared(unittest.TestCase):
    def test_tied_transposed_bias_and_nonlinear(self):
        # Compare against a separate implementation materializing every candidate.
        rng=np.random.default_rng(4180119)
        for _ in range(12):
            w=rng.normal(size=(9,7))
            b=rng.normal(size=9)
            x=rng.normal(size=(11,7))
            grid=[(v,-1.2*v)for v in np.linspace(-3,2,41)]
            expected=[]
            for a,c in [(w[4,2],b[5]),*grid]:
                wt=w.copy()
                wt[4,2]=a
                offset=b.copy()
                offset[5]=c
                state=np.maximum(x@wt.T+offset,0.)@wt
                expected.append(np.tanh(state))
            spec=[dict(weight="weights",bias="bias",activation="relu"),
                  dict(weight="weights",activation="tanh",transpose=True)]
            change=[dict(target="weights",index=[4,2],values=[a for a,_ in grid]),
                    dict(target="bias",index=[5],values=[c for _,c in grid])]
            for tol,k in [(1.e-10,4),(.08,4),(0.,0)]:
                r=predict(dict(weights=w,bias=b),spec,x,change,tolerance=tol,max_rank=k)
                np.testing.assert_array_equal(r["labels"],np.argmax(expected,axis=2))
                diff=np.max(np.abs(np.stack(expected)-r["scores"]),axis=-1)
                self.assertTrue(np.all(diff<=r["estimates"]+1.e-14))
                self.assertLess(r["profile"]["dense_products"],r["profile"]["independent_products"])
                if k==0:self.assertTrue(r["layers"][-1]["full"])
                audit=predict(dict(weights=w,bias=b),spec,x,change,tolerance=tol,max_rank=k,check_all=True)
                np.testing.assert_allclose(audit["scores"],expected,atol=1.e-13)
                self.assertEqual(audit["profile"]["estimate_violations"],0)

    def test_replay_catches_uncertain_and_invalid_estimates(self):
        import workshop_core.path_sweep as engine
        values=dict(w=np.eye(2))
        inp=np.array([[1,1.001],[0,1],[1,0]])
        change=[dict(target="w",index=[0,0],values=[1.0009,1.00095,1.0004,1.003,1.006])]
        layers=[dict(weight="w"),dict(weight="w")]
        r=predict(values,layers,inp,change,tolerance=.2)
        self.assertGreater(r["profile"]["ambiguous"],0)
        self.assertGreater(r["profile"]["recovered_decisions"],0)
        self.assertLess(r["profile"]["repeated_in_full"],len(inp)*5)
        ref=predict(values,layers,inp,change,check_all=True)
        np.testing.assert_array_equal(r["labels"],ref["labels"])
        # Fault injection checks that a bad prediction on a checked row triggers a full fallback.
        original=engine._layer
        def inaccurate(*a,**kw):
            out,err,record=original(*a,**kw)
            out[:,0,1]+=1
            return out,err,record
        with patch.object(engine,"_layer",inaccurate):
            rerun=predict(values,layers,inp,change)
        self.assertTrue(rerun["profile"]["all_replayed"])
        self.assertGreater(rerun["profile"]["estimate_violations"],0)
        np.testing.assert_array_equal(rerun["labels"],ref["labels"])

    def test_compact_before_and_after_branched_edits(self):
        rng=np.random.default_rng(871)
        seen_carry=seen_full=seen_replay=False
        for trial in range(24):
            outdim,indim=rng.integers(3,20,size=2)
            w=rng.normal(size=(outdim,indim))
            b=rng.normal(size=(outdim,))
            t=rng.normal(size=(indim,))
            inputs=rng.normal(size=(12,indim))
            weights=dict(w=w,b=b,t=t)
            spec=[dict(weight="w",bias="t" if j%2 else "b",transpose=bool(j%2))for j in range(6)]
            kind=["linear","relu","tanh","gelu","silu"][trial%5]
            spec[2]["activation"]=kind
            settings=[("w",[1,0]),("w",[2,0]),("w",[1,1]),("b",[1]),("t",[2])]
            changes=[dict(target=k,index=idx,values=rng.normal(size=(33,))) for k,idx in settings]
            truth=[]
            for j in range(-1,33):
                p={k:v.copy()for k,v in weights.items()}
                if j>=0:
                    for e in changes:p[e["target"]][tuple(e["index"])]=e["values"][j]
                a=inputs
                for depth in range(6):
                    a=a@p["w"]+p["t"] if depth%2 else a@p["w"].T+p["b"]
                    if depth!=2:continue
                    if kind=="tanh":a=np.tanh(a)
                    if kind=="relu":a=np.maximum(a,0)
                    if kind=="gelu":a=.5*a*(1+np.vectorize(math.erf)(a/np.sqrt(2)))
                    if kind=="silu":a=a/(1+np.exp(np.clip(-a,-700,700)))
                truth.append(a)
            truth=np.stack(truth)
            for rank,tol in [(2,0.),(21,1e-10),(8,.25)]:
                r=predict(weights,spec,inputs,changes,max_rank=rank,tolerance=tol)
                np.testing.assert_array_equal(r["labels"],truth.argmax(2))
                self.assertTrue(np.all(np.abs(r["scores"]-truth).max(2)<=r["estimates"]+1.e-12))
                self.assertEqual(r["profile"]["estimate_violations"],0)
                seen_carry|=any(i.get("carried_maps",0)>1 for i in r["layers"])
                seen_full|=any(i["full"] for i in r["layers"])
                seen_replay|=r["profile"]["ambiguous"]>0
        self.assertTrue(seen_carry and seen_full and seen_replay)

    def test_blocked_batch_and_distinct_unedited_layers(self):
        r=np.random.default_rng(505)
        weights=dict(first=r.normal(size=(32,19)),middle=r.normal(size=(27,32)),last=r.normal(size=(5,27)))
        layers=[dict(weight=k)for k in weights]
        inputs=r.normal(size=(149,19))
        settings=[dict(target="middle",index=[1,5],values=np.linspace(-4.,4.,64))]
        out=predict(weights,layers,inputs,settings,memory_mib=1)
        direct=predict(weights,layers,inputs,settings,check_all=True)
        self.assertGreater(len(out["layers"]),len(layers))
        self.assertTrue(direct["profile"]["all_replayed"])
        np.testing.assert_array_equal(out["labels"],direct["labels"])
        np.testing.assert_allclose(out["scores"],direct["scores"],rtol=1e-10,atol=1e-10)

    def test_precision_limits_and_wrong_shapes(self):
        w=dict(w=np.eye(3))
        layers=[dict(weight="w")]
        x=np.eye(3)
        e=dict(target="w",index=[1,1],values=[.1,.2])
        for bad in ([e,e],[dict(e,index=[3,0])],[dict(e,values=[np.nan])],[dict(e,target="y")]):
            with self.assertRaises(ValueError):predict(w,layers,x,bad)
        with self.assertRaises(ValueError):
            predict(w,layers,x,[dict(e,values=np.zeros(18000))],memory_mib=1)
        with self.assertRaises(ValueError):predict(w,layers,x,[e],tolerance=1.1)


class Stored(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.p=Path(t.name)
        w=np.array([[1.,0.],[0.,.75]],dtype="<f2")
        np.save(self.p/"test.npy",w)
        self.j=Project(self.p/"test.npy",self.p/"history")
        self.panel=dict(split="validation",batches=[1,3],repeats=3,cases=[
            dict(id="x",input=[1.,1.],accept=[1],families=["writer A"]),
            dict(id="y",input=[1.,.5],accept=[0],families=["writer B"]),
            dict(id="z",input=[0.,1.],accept=[1]),dict(id="w",input=[1.,.8],accept=[0,1])])
        self.plan=dict(layers=[dict(weight="array")],scales=[.00001,.5,1.,1.5,5.],
            direction=[dict(target="array",index=[1,1],delta=.5)])

    def test_stage_winner_from_stored_and_reserve_examples(self):
        r=LiveChain.screen_path(self.j,self.plan,self.panel,stage=True)
        self.assertEqual(r["selected"],2)
        self.assertEqual(r["rows"][0]["changed"],0)
        self.assertTrue(r["rows"][2]["full_schedule"])
        self.assertEqual(r["rows"][2]["gains"],["x"])
        self.assertEqual(r["rows"][-1]["losses"],["y"])
        self.assertEqual(r["rows"][-1]["rewrites"],["w"])
        self.assertEqual(len(self.j.ledger.list()),1)
        self.assertEqual(self.j.read("array",r["revision"])[1,1],1.25)
        with self.assertRaises(ValueError):partition.guard(self.j.ledger,r["revision"],dict(self.panel,split="test"))
        with self.assertRaises(ValueError):screen(self.j,self.plan,dict(self.panel,split="test"))
        self.j.bake(r["revision"],self.p/"saved",weights_only=True)
        self.assertEqual(np.load(self.p/"saved/model/test.npy")[1,1],1.25)

    def test_direction_across_siblings_carries_own_history(self):
        hashes=partition.training_keys([[3.,4.]])
        reserved=partition.training_keys([[7.,19.]])
        other=self.j.stage(dict(edits=[dict(op="set",target="array",slice=[1,1],value=1.25)],
                                exclude=hashes,validation=reserved))
        plan={k:v for k,v in self.plan.items() if k!="direction"}
        r=screen(self.j,dict(plan,toward=other),self.panel,stage=True)
        self.assertEqual(r["selected"],2)
        self.assertEqual(r["coordinates"],1)
        carried=partition.reserved(self.j.ledger,r["revision"])
        self.assertEqual(carried["exclude"],hashes)
        self.assertEqual(carried["validation"],sorted(reserved+partition.panel_keys(self.panel)))
        self.assertNotEqual(other,r["revision"])
        with self.assertRaises(ValueError):
            screen(self.j,dict(self.plan,toward=other),self.panel)
        with self.assertRaises(ValueError):
            screen(self.j,dict(plan,toward=other),dict(self.panel,
                 cases=self.panel["cases"]+[dict(id="leak",input=[3,4],accept=[1])]))
        with self.assertRaises(ValueError):screen(self.j,dict(plan,toward="base"),self.panel)

    def test_preserve_all_ancestors_and_abort_over_budget(self):
        lost=self.j.stage(dict(edits=[dict(op="set",target="array",slice=[1,1],value=3.)]))
        check=screen(self.j,dict(self.plan,scales=[1]),self.panel,parent=lost,stage=True)
        self.assertIsNone(check["revision"])
        self.assertEqual(check["rows"][0]["losses"],["y"])
        self.assertEqual(len(self.j.ledger.list()),1)
        with self.assertRaises(ValueError):
            screen(self.j,dict(self.plan,limits={"max_abs":.02}),self.panel,stage=True)
        self.assertEqual(len(self.j.ledger.list()),1)
