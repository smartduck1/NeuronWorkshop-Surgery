import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

from workshop_core import Project,open_model
from workshop_core.transplant import Alignment, Pair, stage_graft
from workshop_core.common import WorkshopError
from workshop_core.history import undo

SPEC=dict(up="expand",down="project",activation="silu",gate="gate",
          gate_bias="gb",bias="bias")

def make(rng,d,h,o):
    return dict(expand=rng.normal(size=(h,d)),gate=rng.normal(size=(h,d)),
                bias=rng.normal(size=h),gb=rng.normal(size=h),project=rng.normal(size=(o,h)))

class Donors(unittest.TestCase):
    def setUp(self):
        d=tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root=Path(d.name)
        self.rng=np.random.default_rng(8491)
        self.host=make(self.rng,5,7,4)
        self.donor=make(self.rng,3,6,2)
        self.a=self.rng.normal(size=(5,3))
        self.b=self.rng.normal(size=(2,4))
        self.give=Pair(self.donor,SPEC)
        self.take=Pair(self.host,SPEC)
        self.tx=self.rng.normal(size=(83,5))
        self.ty=self.rng.normal(size=(37,2))
        self.x=self.rng.normal(size=(17,5))
        self.fit=Alignment.fit(self.tx,self.tx@self.a,self.ty,self.ty@self.b,ridge=0)
        np.savez(self.root/"host.npz",**self.host)
        np.savez(self.root/"donor.npz",**self.donor)
        self.project=Project(self.root/"host.npz",self.root/"history")

    def test_map_then_widen(self):
        self.assertLess(max(self.fit.error(self.x,self.x@self.a,self.x[:,:2],self.x[:,:2]@self.b).values()),1.e-13)
        data=self.take.graft(self.give,list(range(6)),alignment=self.fit,gain=.7)
        joint=Pair(data,SPEC)
        self.assertEqual(joint.width,13)
        want=self.take.output_on(self.x)+.7*self.give.output_on(self.x@self.a)@self.b
        np.testing.assert_allclose(joint.output_on(self.x),want,rtol=1.e-12,atol=1.e-12)
        self.assertEqual(self.take.width,7)

    def test_replacement_and_undo_after_forgetting_donor(self):
        entry=dict(host=SPEC,donor=SPEC,sources=[1,4],targets=[0,6],alignment=self.fit)
        info=stage_graft(self.project,self.root/"donor.npz",dict(pairs=[entry]))
        self.assertEqual(len(info["pairs"][0]["tensors"]),5)
        rev=info["revision"]
        (self.root/"donor.npz").unlink()
        self.project.bake(rev,self.root/"baked",weights_only=True)
        new=Pair(open_model(self.root/"baked/model/host.npz").read,SPEC)
        old=self.take.hidden(self.x,[0,6])@self.host["project"][:,[0,6]].T
        donor=self.give.hidden(self.x@self.a,[1,4])@self.donor["project"][:,[1,4]].T@self.b
        np.testing.assert_allclose(new.output_on(self.x),self.take.output_on(self.x)-old+donor,atol=1.e-12)
        for key in SPEC.values():
            if key in self.host:
                idx=[1,2,3,4,5]
                a,b=self.host[key],self.project.read(key,rev)
                if key=="project":
                    a,b=a.T,b.T
                np.testing.assert_array_equal(a[idx],b[idx])
        undo(self.root/"baked",self.root/"history",self.root/"recover")
        with np.load(self.root/"recover/model/host.npz")as t:
            for k,v in self.host.items():
                np.testing.assert_array_equal(t[k],v)

    def test_match_channels_in_a_shuffled_network(self):
        a=self.host
        p=[6,4,5,3,0,1,2]
        moved={k:(v[:,p] if k=="project"else v[p])for k,v in a.items()}
        moved["expand"]=moved["expand"].T
        moved["project"]=moved["project"].T
        spec=dict(SPEC,transpose=["up","down"])
        alt=Pair(moved,spec)
        result=self.take.suggest(alt,self.x,self.x,count=7,min_similarity=.999999)
        self.assertEqual(sorted((v["source"],v["target"])for v in result),list(enumerate(p)))
        data=alt.graft(self.take,[2,0],targets=[1,5])
        raw=Pair(data,spec)
        np.testing.assert_array_equal(raw.weights["up"][1],a["expand"][2])
        np.testing.assert_array_equal(raw.weights["down"][:,1],a["project"][:,2])
        self.assertEqual(alt.suggest(self.take,self.x*0,self.x*0,count=1,min_similarity=.5),[])

    def test_anchors_and_files(self):
        np.savez(self.root/"maps.npz",a=self.a,b=self.b)
        row=dict(host=SPEC,donor=SPEC,sources=[0],targets=[2],alignment={
            k:dict(file="maps.npz",key=label)for k,label in [("incoming","a"),("outgoing","b")]},
            guard=dict(inputs=self.x.tolist(),max_abs=1.e-9))
        plan=self.root/"recipe.json"
        def apply():
            plan.write_text(json.dumps(dict(pairs=[row])))
            return stage_graft(self.project,self.root/"donor.npz",plan)
        with self.assertRaisesRegex(WorkshopError,"Protected"):
            apply()
        self.assertEqual(self.project.ledger.list(),[])
        row["guard"]["max_abs"]=1.e8
        saved=apply()
        self.assertEqual(saved["pairs"][0]["guard"]["samples"],17)

    def test_noncompatible(self):
        with self.assertRaisesRegex(WorkshopError,"maps"):
            self.take.graft(self.give,[0])
        for src,dst in [([6],[0]),([1,1],[0,2]),([1,2],[0]),([1],[7])]:
            with self.assertRaises(WorkshopError):
                self.take.graft(self.give,src,targets=dst,alignment=self.fit)
        different=Pair(self.donor,dict(SPEC,activation="gelu"))
        with self.assertRaises(WorkshopError):
            self.take.graft(different,[0],alignment=self.fit)
        with self.assertRaises(WorkshopError):
            self.take.graft(self.give,[0],strength=.5,alignment=self.fit)
        with self.assertRaises(WorkshopError):
            Alignment.fit(self.tx*0,self.tx@self.a,self.ty,self.ty@self.b)
