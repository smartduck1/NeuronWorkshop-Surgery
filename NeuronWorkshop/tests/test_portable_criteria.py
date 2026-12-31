"""Independent error calculations, quality anchors and mismatched repeated outputs."""
import copy
import math
from pathlib import Path
import random
import tempfile
import unittest
import numpy as np

from workshop_core import Project,evaluate
from workshop_core import criteria
from workshop_core.campaign import Campaign
from workshop_core.common import WorkshopError
from workshop_core.evaluation import panel_spec,replay_check
from workshop_core.runners import response
from wsp_tools.wsp_native_ab import compare


def row(grade,reference,**settings):
    return dict(id="quality",input=[1.],accept=[reference],grade=grade,tolerance=1.,**settings)


def slow(a,b):
    d=list(range(len(b)+1))
    for i,x in enumerate(a):
        z=[i+1]
        for j,y in enumerate(b):
            z.append(min(z[-1]+1,d[j+1]+1,d[j]+(x!=y)))
        d=z
    return d[-1]


class Measures(unittest.TestCase):
    def test_contrast_nonlanguage_classes(self):
        from workshop_lab.frontier.scope import stress
        examples=[["mint","rosemary","clove","cumin"],["sage","thyme","cinnamon","coriander"]]
        result=stress(examples,["herb A","herb B","spice A","spice B"],["12","45","67","89"])
        self.assertEqual(result["transfer"][-1][1],"89")
        self.assertEqual(result["similar_transfer"][-1][1],"spice B")
        self.assertEqual(len(result["transfer"]),8)

    def test_text_distance(self):
        rng=random.Random(72)
        for _ in range(180):
            a,b=([rng.randrange(7) for _ in range(rng.randrange(100))] for _ in range(2))
            self.assertEqual(criteria.distance(a,b),slow(a,b))
        self.assertEqual(criteria.error(row("wer",""),"x y"),2.)
        self.assertEqual(criteria.error(row("wer","Keep that Blue roof",ignore_case=True),"keep  that roof"),.25)
        self.assertEqual(criteria.error(row("cer","pá"),"pa\u0301"),0.)
        self.assertAlmostEqual(criteria.error(row("cer","skew 45°"),"skew 46°"),1/8)
        self.assertEqual(criteria.error(row("wer","one")|dict(accept=["one","two"]),"two"),0.)

    def test_array_measurements(self):
        def err(m,a,b):return criteria.error(row(m,a),b)
        self.assertAlmostEqual(err("box_error",[0,0,4,4],[2,0,6,4]),2/3)
        self.assertAlmostEqual(err("mae",[[2],[3]],[[1],[6]]),2)
        self.assertAlmostEqual(err("rmse",[[2],[3]],[[1],[6]]),math.sqrt(5))
        self.assertAlmostEqual(err("max_abs",[[2],[3]],[[1],[6]]),3)
        self.assertAlmostEqual(err("cosine_distance",[2,3],[-2,-3]),2)
        self.assertAlmostEqual(err("cosine_distance",[1e300,1],[1e290,1e-20]),0)
        self.assertIsNone(err("cosine_distance",[1,0],[0,0]))
        self.assertIsNone(err("mae",[2],[[1]]))
        self.assertIsNone(err("mae",[1],[True]))
        self.assertIsNone(err("mae",[-1e308],[1e308]))
        self.assertIsNone(err("cer","example",[]))
        self.assertIsNone(err("box_error",[0,0,4,4],[3,1,2,4]))

    def test_reject_bad_references_and_grading_options(self):
        for case in (row("mae",[]),row("mae",[1])|{"accept":[[1],[1,2]]},
                     row("cosine_distance",[0,0]),row("wer",None),row("cer","a",max_drift=-.1),
                     row("cer","b",reference_error=.2),row("wer","a",min_improvement=0),
                     row("mae",[0],ignore_case=True),row("box_error",[0,0,1,0]),
                     row("numeric",1,max_drift=0),row("exact",True,ignore_case=False)):
            with self.subTest(case=case),self.assertRaises(ValueError):
                panel_spec(dict(cases=[case]))

    def test_multichannel_features(self):
        t=np.arange(16384,dtype=float)/44000
        a=np.stack([np.cos(2*np.pi*f*t)for f in (110,440,880)])
        noisy=a+np.random.default_rng(69).normal(0,.1,a.shape)
        self.assertAlmostEqual(criteria.error(row("rmse",a.tolist()),noisy.tolist()),
                              np.sqrt(np.mean((a-noisy)**2)))


class Forward:
    """One independent scalar linear regressor with optional observed measurement noise."""
    identity="regression"
    def __init__(self):
        self.noise=0
    def __call__(self,path,req):
        with np.load(path,allow_pickle=False)as x:
            w=float(x["w"][0])
        return response(req,[dict(id=r["id"],stop="stop",answer=[w*r["input"][0]+self.noise*req["repeat"]])
                             for r in req["items"]])


class Protection(unittest.TestCase):
    def setUp(self):
        d=tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root=Path(d.name)
        self.base=self.root/"weights.npz"
        np.savez(self.base,w=np.array([.75],np.float32))
        self.j=Project(self.base,self.root/"history")
        self.rev=self.j.stage(dict(edits=[dict(target="w",op="add",value=[-.5])]))
        self.second=self.j.stage(dict(edits=[dict(target="w",op="add",value=[.25])]),parent=self.rev)
        self.panel=dict(cases=[row("mae",[0],max_drift=0.,min_improvement=.125)])
        self.runner=Forward()

    def test_slip_after_gain_even_when_all_are_within_tolerance(self):
        e=evaluate(self.j,self.rev,self.panel,self.runner)
        self.assertTrue(e["summary"]["eligible"])
        self.assertEqual(e["summary"]["gains"],["quality"])
        e=evaluate(self.j,self.second,self.panel,self.runner)
        q=e["summary"]["cases"][0]
        self.assertEqual((q["before"],q["after"],q["gain"],q["loss"]),(True,True,False,True))
        self.assertEqual(q["quality"]["improvement"],.25)
        self.assertEqual(q["quality"]["first_drift"],dict(reference=self.rev,first_observed_bad=self.second))
        self.assertFalse(e["summary"]["passed"])

    def test_replay_uses_exact_measured_limit(self):
        e=evaluate(self.j,self.rev,self.panel,self.runner)
        self.runner.noise=.125
        # The candidate still improves the base but falls short of its repeated measurement.
        with self.assertRaises(WorkshopError):
            self.j.bake(self.rev,self.root/"blocked",evidence=e,replay=replay_check(e,self.runner))
        self.runner.noise=0
        self.assertTrue(self.j.bake(self.rev,self.root/"accepted",evidence=e,
                                    replay=replay_check(e,self.runner))["runtime_replay"])

    def test_independent_models_keep_regression_labels(self):
        other=self.root/"other.npz"
        np.savez(other,w=np.array([.875],np.float64))
        q=compare(self.base,other,self.panel,self.runner)["summary"]
        self.assertEqual(q["losses"],["quality"])
        self.assertEqual(q["cases"][0]["quality"]["after"],.875)
        self.assertFalse(q["eligible"])

    def test_protect_best_independent_trial(self):
        def make(name,d):
            return dict(name=name,edits=[dict(target="w",op="add",value=[d])])
        plan=dict(groups=[make("a",-.5),make("b",-.25)],references=["10"])
        val=dict(self.panel,split="validation")
        campaign=Campaign(self.j,self.root/"search",plan,val,self.runner)
        observed=campaign.run(5)
        trial=next(r for r in observed["ranking"] if r["mask"]=="01")
        self.assertFalse(trial["eligible"])
        self.assertEqual(trial["losses"],["quality"])
        campaign.freeze()
        test=copy.deepcopy(self.panel)
        test.update(split="test")
        test["cases"][0]["input"]=[2.]
        r=campaign.confirm(test)
        self.assertEqual(r["payload"]["panel"]["cases"][0]["reference_error"],.5)
