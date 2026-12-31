"""Band scaling must respect the effective weight, including after a change of LoRA basis."""
import tempfile
import unittest
from pathlib import Path
import numpy as np

from workshop_core import Project
from workshop_core.common import WorkshopError
from workshop_core.spectrum import band
from workshop_core.runners import Sequential
from wsp_tools.wsp_qwen4_surgery_lab import build_surgical_loop_candidate, explore, run_eval_arm


class Bands(unittest.TestCase):
    def test_reparametrization_and_tail(self):
        rng=np.random.default_rng(199)
        a=rng.normal(size=(4,11))
        b=rng.normal(size=(9,4))
        u,s,vh=np.linalg.svd(b@a,full_matrices=False)
        s[1:3]*=.7
        expected=(u*s)@vh
        for basis in [np.eye(4),np.diag([2.,.5,4.,6.]),rng.normal(size=(4,4))]:
            x=b@np.linalg.inv(basis)
            y=basis@a
            l,r,meta=band(x,2,.7,start=1,right=y)
            self.assertTrue(meta["product"])
            np.testing.assert_allclose((x+l@r)@y,expected,atol=1.e-11)
        l,r,_=band(b@a,2,.7,start=1)
        np.testing.assert_allclose(b@a+l@r,expected,atol=1.e-11)

    def test_ties_empty_rank_and_limits(self):
        for data,rank,gain in [(np.eye(3),1,1.1),(np.diag([1.,0.]),2,1.2),(np.eye(2),2,0.),(np.eye(2),1,1.)]:
            with self.assertRaises(WorkshopError):band(data,rank,gain)
        a,b,_=band(np.eye(2),2,1.5)
        np.testing.assert_allclose(a@b,np.eye(2)*.5)

    def test_prepared_plan_and_bake(self):
        with tempfile.TemporaryDirectory()as tmp:
            d=Path(tmp)
            a=np.diag([9.,1.]).astype("f4")
            b=np.diag([1.,2.]).astype("f4")
            gates=np.array([1.,-1.],"f4")
            np.savez(d/"m.npz",x=a,out=b,gate=gates,skip=gates)
            project=Project(d/"m.npz",d/"history")
            settings=dict(gates=["skip","gate"],ramp=[.25,.5],bands=[
                      dict(target="out",right="x",rank=1,gain=1.5)])
            prepared=d/"plan"
            build_surgical_loop_candidate(project,settings,prepare_only=prepared)
            rev=project.stage(prepared/"recipe.json")
            other=build_surgical_loop_candidate(project,settings)
            self.assertEqual(rev,other["revision"])
            np.testing.assert_array_equal(project.read("out",rev),np.diag([1.5,2.]))
            np.testing.assert_array_equal(project.read("x",rev),a)
            np.testing.assert_array_equal(project.read("gate",rev),gates+.5)
            np.testing.assert_array_equal(project.read("skip",rev),gates+.25)
            with self.assertRaisesRegex(WorkshopError,"another checkpoint"):
                project.stage(prepared/"recipe.json",parent=rev)
            runner=Sequential([dict(weight="out",bias="gate")])
            panel=dict(split="validation",cases=[dict(input=[2.,2.25],accept=[0],id="a")])
            data=run_eval_arm(project,rev,panel,runner)
            self.assertTrue(data["summary"]["passed"])
            study=explore(project,prepared,d/"study",panel,runner)
            self.assertEqual(study.run(3)["measured"],3)
            self.assertIsNotNone(study.diagnose("a",focus="001"))
            with self.assertRaisesRegex(WorkshopError,"another checkpoint"):
                explore(project,prepared,d/"wrong",panel,runner,parent=rev)
            file=prepared/"U-0.npy"
            file.write_bytes(b"changed")
            with self.assertRaisesRegex(WorkshopError,"checksum"):
                project.stage(prepared/"recipe.json")
            project.bake(rev,d/"out",weights_only=True)
            with np.load(d/"out/model/m.npz",allow_pickle=False) as z:
                np.testing.assert_array_equal(z["out"],np.diag([1.5,2.]))
