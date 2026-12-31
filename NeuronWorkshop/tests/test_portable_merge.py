"""Merges target named components instead of presuming a language model layout."""
from pathlib import Path
import tempfile,unittest

import numpy as np

from workshop_core import Project
from workshop_core.history import undo
from workshop_core.merge import parse_bias_edits,stage_bias,stage_merge,directions


class Merge(unittest.TestCase):
    def setUp(self):
        root=tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.path=p=Path(root.name)
        w=np.arange(12,dtype="f").reshape(3,4)
        b=np.array([1,2,3,4],dtype=np.float16)
        np.savez(p/"base.npz",w=w,b=b)
        np.savez(p/"a.npz",W=w+1,b=b)
        np.savez(p/"ref.npz",kernel=w.T-4,b=b)
        np.savez(p/"donor.npz",kernel=w.T+2,b=b)
        self.base=Project(p/"base.npz",p/"ledger")
        self.plan=dict(targets=["w"],sources=[
            dict(model="a.npz",weight=2.,names=dict(w="W")),
            dict(model="donor.npz",weight=3.,names=dict(w="kernel"),transpose=["w"],reference="ref.npz")])
    def test_merge_and_deferred_export(self):
        j=self.base
        p=self.path
        initial=j.read("w")
        parent=stage_bias(j,"b","0:.5,3:-.25")["revision"]
        info=stage_merge(j,dict(self.plan,guards={"w":[[1,0,0,0]]}),parent=parent,source_dir=p)
        rev=info["revision"]
        self.assertEqual(info["targets"]["w"]["protected_rank"],1)
        self.assertEqual(info["targets"]["w"]["stored_drift"],0)
        expected=initial.copy()
        expected[:,1:]+=4
        np.testing.assert_array_equal(j.read("w",rev),expected)
        np.testing.assert_array_equal(j.read("b",rev),[1.5,2,3,3.75])
        for name in ("a.npz","donor.npz","ref.npz"):(p/name).unlink()
        j.bake(rev,p/"bake",weights_only=True)
        (p/"base.npz").unlink()
        report=undo(p/"bake",j.root,p/"undo",to=parent)
        self.assertEqual(report["restored"],parent)
        with np.load(p/"undo"/"model"/report["entry"])as data:
            self.assertEqual(data["w"].tobytes(),initial.tobytes())
            self.assertEqual(data["b"].tobytes(),np.array([1.5,2,3,3.75],dtype=np.float16).tobytes())
        original=undo(p/"bake",j.root,p/"original")
        with np.load(p/"original"/"model"/original["entry"])as data:
            self.assertEqual(data["b"].tobytes(),np.arange(1,5,dtype=np.float16).tobytes())
    def test_missing_or_duplicate_source(self):
        for change in [dict(targets=["x"]),dict(sources=self.plan["sources"]*2),
                       dict(sources=[dict(model="../a",weight=1.)]),
                       dict(method="bogus"),dict(guards={"w":[[1,1]]})]:
            with self.assertRaises(ValueError):stage_merge(self.base,dict(self.plan,**change),source_dir=self.path)
        self.assertFalse(self.base.ledger.list())
    def test_bias(self):
        self.assertEqual(parse_bias_edits("3:-.7, 2: 1"),{3:-.7,2:1})
        for text in ("4:1","-1:1","2:1,2:0","1:nan","0:1,3:1e-7"):
            with self.assertRaises(ValueError):stage_bias(self.base,"b",text)
        self.assertFalse(self.base.ledger.list())
    def test_operators(self):
        x=np.array([[2,0,3,0],[0,1,1,2]])
        y=np.array([[-1,0,-3,3],[1,1,0,6]])
        q,info=directions([x,y],[1,1],method="ties")
        np.testing.assert_array_equal(q,[[2,0,0,3],[1,1,1,4]])
        self.assertEqual(info["conflicts"],2)
        for mode in ("mean","sum","ties","della","isoc","tsv"):
            q,info=directions([x,y],[1,.5],method=mode,density=.5)
            self.assertTrue(np.isfinite(q).all())
            self.assertGreater(info["norm"],0.)
        q,_=directions([x],[1.],method="tsv")
        np.testing.assert_allclose(x,q,atol=1e-7)
        q,_=directions([x],[1.],method="isoc",equalize=0)
        np.testing.assert_allclose(x,q,atol=1e-7)
        q,_=directions([x],[1.],density=.25)
        self.assertEqual(np.count_nonzero(q),2)
