"""Direct readback checks using independent NumPy occupancy and delta calculations."""
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import numpy as np

from workshop_core import Project
from workshop_core.common import WorkshopError
from workshop_core.diagnostics import inspect_tensor,survey
from workshop_core.tree import save_tree
from workshop_core import streaming


class WeightMaps(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.base=np.zeros((5,2,7),dtype="f4")
        self.base[:3,:,2:]=np.arange(30).reshape(3,2,5)
        source=save_tree({"conv":self.base,"scalar":np.array(2.0),"frozen":np.ones(17,"i4")},
                        self.root/"src")
        self.j=Project(source,self.root/"journal")
        self.rev=self.j.stage(dict(edits=[dict(target="conv",op="scatter",mode="set",
                    indices=[[0,0,3],[4,0,0],[3,0,0]],value=[0,1,5])]))

    def test_maps_and_peaks_across_boundaries(self):
        with mock.patch.object(streaming,"ELEMENTS",9):
            r=inspect_tensor(self.j,"conv",self.rev,against="base",grid=5)
        actual=self.j.read("conv",self.rev)
        view=actual.reshape(5,14)
        self.assertEqual(r["shape"],[5,2,7])
        self.assertEqual(r["changed"],3)
        self.assertEqual(r["became_zero"],1)
        self.assertEqual(r["became_nonzero"],2)
        self.assertEqual(r["peaks"][0]["index"],[3,0,0])
        self.assertEqual(r["rows"]["all_zero"],int(np.sum(~np.any(view,axis=1))))
        self.assertEqual(r["columns"]["all_zero"],int(np.sum(~np.any(view,axis=0))))
        self.assertAlmostEqual(r["density"],np.mean(view!=0))
        self.assertAlmostEqual(r["rms"],np.sqrt(np.mean(view.astype(float)**2)))
        self.assertEqual(np.asarray(r["grid"]["changed"]).sum(),3)
        self.assertAlmostEqual(r["change_rms"],np.sqrt(np.mean((actual.astype(float)-self.base)**2)))
        self.assertEqual(self.j.compare("base",self.rev)["tensors"][0]["index"],[3,0,0])

    def test_full_survey(self):
        report=survey(self.j,self.rev,against="base")
        self.assertEqual(report["skipped"][0]["name"],"frozen")
        self.assertEqual(report["total"],self.base.size+1)
        self.assertEqual(report["changed"],3)
        scalar=inspect_tensor(self.j,"scalar",grid=8)
        self.assertEqual(scalar["grid"]["mean"],[[2.]])
        self.assertEqual(scalar["peaks"][0]["index"],[])
        self.assertEqual(inspect_tensor(self.j,"conv",top=0)["peaks"],[])
        with self.assertRaises(WorkshopError):survey(self.j,match="missing")

    def test_scalar_fill_and_opt_in(self):
        with mock.patch.object(streaming,"ELEMENTS",9):
            with self.assertRaises(WorkshopError):
                self.j.stage(dict(edits=[dict(op="add",target="conv",value=.5)]))
            rev=self.j.stage(dict(edits=[dict(op="add",target="conv",value=.5,broadcast=True)]))
            np.testing.assert_array_equal(self.j.read("conv",rev),self.base+.5)
            with self.assertRaises(WorkshopError):
                self.j.stage(dict(edits=[dict(op="set",target="conv",value=[2.,3.],broadcast=True)]))
