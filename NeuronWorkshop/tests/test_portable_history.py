from pathlib import Path
import numpy as np
import json
import unittest
from tempfile import TemporaryDirectory

from workshop_core import Project,open_model
from workshop_core.common import WorkshopError,digest,load
from workshop_core.history import Ledger,undo,verify_bake


class RevisionTest(unittest.TestCase):
    def setUp(self):
        d=TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.folder=Path(d.name)
        self.weights=np.arange(60,dtype="f4").reshape(10,6)/60
        self.base=self.folder/"source.npz"
        self.history=self.folder/"changes"
        np.savez(self.base,w=self.weights, b=np.arange(10,dtype="f2"))
        self.project=Project(self.base,self.history)

    def stage(self,**options):
        return self.project.stage(dict(edits=[dict(target="w", **options)]))

    def test_fork_offline_undo(self):
        donor=self.folder/"donor.npy"
        np.save(donor,self.weights*1.2)
        first=self.project.stage(dict(edits=[
            dict(target="w",op="channels",indices=[1,2],axis=0,sources=[3,4],value={"file":donor.name}),
            dict(target="b",op="add",slice=[1],value=0.25)]),source_dir=self.folder)
        donor.unlink()
        second=self.project.stage(dict(edits=[dict(target="w",op="set",slice=[2,1],value=-0.5)]),parent=first)
        third=self.project.stage(dict(edits=[dict(target="w",op="scale",scale=-1.0)]),parent=first)
        self.assertEqual(self.project.compare(first,second)["tensors"][0]["changed"],1)
        self.assertEqual(len(Ledger(self.history).list(deep=True)),3)
        self.assertEqual(self.project.read("w",second)[2,1],-0.5)
        self.assertAlmostEqual(self.project.read("w",third)[2,1],-self.weights[4,1]*1.2)
        del self.project
        new=Project(self.base,self.history,create=False)
        dest=self.folder/"approved"
        with self.assertRaises(WorkshopError):
            new.bake(second,dest)
        new.bake(second,dest,weights_only=True)
        with self.assertRaises(WorkshopError):
            new.bake(third,dest,weights_only=True)
        rec,model=verify_bake(dest)
        self.assertEqual(model.read("w")[2,1],-0.5)
        self.assertEqual(rec["status"],"storage-only")
        np.testing.assert_array_equal(open_model(self.base).read("w"),self.weights)
        self.base.unlink()
        undo(dest,self.history,self.folder/"recovered")
        restored=open_model(self.folder/"recovered/model/source.npz")
        np.testing.assert_array_equal(restored.read("w"),self.weights)
        np.testing.assert_array_equal(restored.read("b"),np.arange(10,dtype="f2"))

    def test_minimal_runtime(self):
        rev=self.stage(op="low_rank",B=np.ones((10,2)),A=np.ones((2,6)),alpha=0.5)
        np.testing.assert_allclose(self.project.read("w",rev),self.weights+.5)
        again=self.stage(op="low_rank",B=np.ones((10,2)),A=np.ones((2,6)),alpha=0.5)
        self.assertEqual(rev,again)
        self.assertTrue(self.project.verify(rev)["tensors"]["w"])

    def test_wrong_base_and_tamper(self):
        rev=self.stage(op="scatter",indices=[[0,0],[9,5]],value=[1.0,1.0])
        payload=self.project.ledger.payload(rev,0)
        payload.write_bytes(payload.read_bytes()[:-1])
        with self.assertRaises(WorkshopError):
            self.project.bake(rev,self.folder/"bad",weights_only=True)
        self.assertFalse((self.folder/"bad").exists())
        np.savez(self.base,w=self.weights+1,b=np.arange(10,dtype="f2"))
        with self.assertRaises(WorkshopError):
            Project(self.base,self.history)
        with self.assertRaises(WorkshopError):
            self.project.verify_base()

    def test_interrupted_bake(self):
        rev=self.stage(op="rotate",axis=1,indices=[1,2],radians=0.2)
        def fail(path):
            self.assertTrue(path.is_file())
            raise KeyboardInterrupt()
        target=self.folder/"attempt"
        with self.assertRaises(KeyboardInterrupt):
            self.project.bake(rev,target,replay=fail,weights_only=True)
        self.assertFalse(target.exists())
        self.assertFalse(any(p.name.startswith(".") for p in self.folder.iterdir()))
        self.project.bake(rev,target,replay=lambda f:True,weights_only=True)
        self.assertTrue(verify_bake(target)[0]["runtime_replay"])

    def test_refuses_ambiguous_recipes(self):
        for op in [
            dict(op="scale",scale=float('nan')),
            dict(op="scale",scale=1),
            dict(op="add",value=1.0),
            dict(op="set",slice=[[1,999],0],value=[0.0]*9),
            dict(op="add",value=[[1]]),
            dict(op="low_rank",A=np.ones((2,6)),B=np.ones((10,3))),
            dict(op="scatter",indices=[[0,0],[0,0]],value=[1,-1]),
            dict(op="channels",indices=[1,1],axis=0,value=self.weights,sources=[2,3]),
            dict(op="scale",scale=0.5,accidental=True),
        ]:
            with self.assertRaises((ValueError,FloatingPointError)):
                self.stage(**op)
        with self.assertRaises(WorkshopError):
            self.project.stage(dict(edits=[dict(target="w",op="add",value=self.weights)],
                                   limits={"rms":0.01}))
        self.assertFalse(self.project.ledger.list())

    def test_composed_precision(self):
        h=self.history
        r=self.project.stage(dict(edits=[dict(target="b",slice=[7],op="add",value=0.001)]*4))
        self.assertNotEqual(self.project.read("b",r)[7],7.0)
        with self.assertRaises(WorkshopError):
            self.project.stage(dict(edits=[dict(target="b",slice=[7],op="add",value=0.001)]))
        self.assertEqual(Ledger(h).read(r)["changes"][0]["metrics"]["changed"],1)

    def test_large_xor_stream(self):
        n=550000
        base=self.folder/"l.npz"
        np.savez(base,x=np.random.default_rng(22).normal(size=n))
        j=Project(base,self.folder/"large")
        r=j.stage(dict(edits=[dict(target="x",op="scale",scale=-0.097)]))
        j.bake(r,self.folder/"L",weights_only=True)
        undo(self.folder/"L",j.root,self.folder/"R")
        self.assertEqual(open_model(self.folder/"R/model/l.npz").raw("x"),open_model(base).raw("x"))
