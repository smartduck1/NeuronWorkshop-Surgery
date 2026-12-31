"""A correlation can nominate a circuit. Only new behavioral tests can approve the weights."""
import unittest
import tempfile
from pathlib import Path
import numpy as np

from workshop_core import Project
from workshop_core.common import WorkshopError
from workshop_core.wiring import propose,validate_matches,compile_groups
from workshop_core.campaign import Campaign
from workshop_core.runners import Sequential
from workshop_core.transplant import Pair


class Connections(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        rng=np.random.default_rng(343)
        self.fit,self.check=rng.normal(size=(2,64,2))
        self.host=dict(up=np.eye(2),down=np.diag([1.,.5]))
        self.donor=dict(up=np.eye(2)[::-1],down=np.diag([1.,1.5])[:,::-1])
        self.spec=dict(up="up",down="down",activation="linear")
        self.site=dict(host=self.spec,donor=self.spec,match={"count":2},strength=1.,
                       fit_host=self.fit,fit_donor=self.fit,check_host=self.check,check_donor=self.check)
        self.base=self.root/"base.npz"
        np.savez(self.base,**self.host)
        self.path=self.root/"donor.npz"
        np.savez(self.path,**self.donor)
        self.j=Project(self.base,self.root/"history")

    def test_calibration_shuffled_rejection_and_overlap(self):
        clean=propose(self.j,self.path,dict(sites=[self.site]))
        self.assertTrue(clean["has_proposals"])
        matches=clean["sites"][0]["matches"]
        self.assertEqual(len(matches),2)
        self.assertTrue(all(x["passes"]and x["target"]!=x["source"]for x in matches))
        self.assertEqual(len(clean["campaign"]["groups"]),1)
        self.assertFalse(self.j.ledger.list())
        shuffled=propose(self.j,self.path,dict(sites=[dict(self.site,check_donor=np.roll(self.check,3,axis=0))]))
        self.assertFalse(shuffled["has_proposals"])
        self.assertEqual(len(shuffled["sites"][0]["matches"]),2)
        with self.assertRaisesRegex(WorkshopError,"disjoint"):
            propose(self.j,self.path,dict(sites=[dict(self.site,check_donor=self.fit)]))
        with self.assertRaisesRegex(WorkshopError,"Repeated"):
            propose(self.j,self.path,dict(sites=[dict(self.site,check_donor=np.zeros_like(self.check),
                                                   check_host=np.zeros_like(self.check))]))

    def test_portable_plan_creates_actual_weight(self):
        out=propose(self.j,self.path,dict(sites=[self.site]))
        self.path.unlink()
        ref=compile_groups(self.j,out)
        np.testing.assert_array_equal(self.j.read("down",ref),np.diag([1.,1.5]))
        out["campaign"]["groups"][0]["edits"][0]["value"]=[99,99]
        with self.assertRaises(WorkshopError):compile_groups(self.j,out)

    def test_connected_search_on_fresh_inputs(self):
        x=propose(self.j,self.path,dict(sites=[self.site]))
        def panel(z,split):
            return dict(split=split,batches=[1,2],cases=[
                dict(id="repair",input=[z,z],accept=[1]),dict(id="keep",input=[2*z,z],accept=[0])])
        engine=Sequential([{"weight":"up"},{"weight":"down"}])
        search=Campaign(self.j,self.root/"trials",x["campaign"],panel(1,"validation"),engine)
        self.assertEqual(search.run(2)["winner"]["mask"],"1")
        search.freeze()
        report=search.confirm(panel(2,"test"))
        self.assertEqual(report["summary"]["gains"],["repair"])
        self.assertEqual(report["summary"]["losses"],[])

    def test_transposed_and_gated(self):
        rng=np.random.default_rng(100)
        spec=dict(self.spec,gate="gate",bias="bias",transpose=["up","gate","down"])
        a={**self.host,"gate":np.eye(2),"bias":np.array([.3,.4])}
        b={"up":np.eye(2)[::-1].T,"gate":np.eye(2)[::-1].T,"down":self.donor["down"].T,
           "bias":np.array([.41,.31])}
        np.savez(self.root/"gate.npz",**a)
        np.savez(self.path,**b)
        j=Project(self.root/"gate.npz",self.root/"gate")
        out=propose(j,self.path,dict(sites=[dict(self.site,host=spec,donor=spec)]))
        rev=compile_groups(j,out)
        result=Pair(lambda k:j.read(k,rev),spec)
        donor=Pair(b,spec)
        x=rng.normal(size=(17,2))
        np.testing.assert_allclose(result.output_on(x),donor.output_on(x),atol=1e-9)

    def test_ambiguous_best_does_not_starve_other_sites(self):
        rng=np.random.default_rng(7)
        x=rng.normal(size=(200,3))
        first=Pair(dict(up=np.array([[1,0,0],[1,0,0],[0,1,0]]),down=np.eye(3)),self.spec)
        second=Pair(dict(up=np.array([[1,0,0],[0,1,.1]]),down=np.eye(2)),self.spec)
        row=first.suggest(second,x,x,count=1,min_margin=.3,min_similarity=.6)
        self.assertEqual([(p["target"],p["source"]) for p in row],[(2,1)])

    def test_files(self):
        np.savez(self.root/"obs.npz",fit=self.fit,held=self.check)
        def read(k):return dict(file="obs.npz",key=k)
        site=dict(self.site,fit_host=read("fit"),fit_donor=read("fit"),check_host=read("held"),check_donor=read("held"))
        out=propose(self.j,self.path,dict(sites=[site]),source_dir=self.root)
        self.assertTrue(out["has_proposals"])
