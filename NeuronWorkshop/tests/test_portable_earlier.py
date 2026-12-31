"""Offline replay and the earlier standalone demonstrations need no private checkpoints."""
from pathlib import Path
import io,tempfile,unittest,importlib.util
from contextlib import redirect_stdout
import numpy as np
from workshop_core.common import load
from workshop_lab.live import ink_compare,ink_native,pinpoint,q_native,q_repair,repair
from workshop_lab.chain import intervene
from wsp_tools import live_rubric


class NumericRunner:
    """Two conflicting features and a constant guard. The best joint setting lies between endpoints."""
    def run(self,item,spec,tag,**cfg):
        a=spec[0]
        k=item["id"]
        diff={"earlier":.75-a,"later":a-.25,"anchor":1.}[k]
        trace=dict(first=np.array([diff]),last=np.array([diff]))
        if "restore"in cfg:diff=cfg["restore"][1][0]
        value=1 if diff>0 else 2
        if "inject"in cfg:value=cfg["inject"][1]
        row=dict(id=k,prompt_ids=[ord(k[0])],answer=str(value),ids=[value],ok=value==1,stop="stop",
                 free=not ("inject"in cfg or "restore"in cfg),reason="rank",watch=cfg.get("watch"),
                 scores=[dict(watched=[diff,0.],preferred=value,logits=sorted([diff,0.],reverse=True))])
        return row,trace


class Ranks(unittest.TestCase):
    def setUp(self):
        self.items=[dict(id=k,prompt=k,kind="int",group="signed",expected=1)for k in ("earlier","later","anchor")]
        self.bank=ink_compare.unique(self.items)
        self.engine=NumericRunner()
        self.bounds=ink_native.limits(2,1)
        self.a,self.b=[{k:self.engine.run(v,spec,"run")[0] for k,v in self.bank.items()}for spec in self.bounds]
    def test_check_and_repeat(self):
        item=self.bank["earlier"]
        a=self.a["earlier"]
        self.assertTrue(live_rubric.reviewed(item,dict(a,ok=False,answer="Sum = 1")))
        self.assertFalse(live_rubric.reviewed(item,dict(a,ok=True,answer="2")))
        self.assertFalse(live_rubric.reviewed(item,dict(a,ok=True,stop="length")))
        self.assertFalse(repair.repeated(item,a,dict(a,answer="9")))
        self.assertTrue(repair.repeated(item,a,dict(a,ids=[3],answer="+1.0")))
        with self.assertRaises(ValueError):ink_compare.unique(self.items+[dict(item,expected=4)])
        with self.assertRaises(ValueError):ink_native.limits(0,2)
        self.assertEqual(len(ink_compare.unique(self.items+[dict(item,id="duplicate")])),3)
        flags=repair.confirm(self.engine,self.bank,{"start":self.bounds[0],"between":(.5,.5,1)},"final")
        self.assertEqual(flags,{"start":2,"between":3})
        self.assertEqual(set(repair.directions(self.bank,self.a,self.b)),{"earlier","later"})
        with self.assertRaises(ValueError):repair.directions(self.bank,{**self.a,"earlier":dict(a,free=False)},self.b)
    def test_trace(self):
        result=repair.causal(self.engine,self.bank,self.a,self.b,*self.bounds)
        self.assertEqual(len(result),2)
        for x in result:
            self.assertEqual(x["first"],0)
            self.assertTrue(all(row["correct"]for row in x["restored"]))
            self.assertFalse(x["broken"]["correct"])
        a=self.a["earlier"]
        intervene.same(a,dict(a))
        intervene.checked(a,a,0,None)
        self.assertGreater(intervene.gap(a,0),0)
        self.assertEqual(intervene.brief(a)["ids"],[1])
        self.assertEqual(intervene.toggle("01",0),"11")
        with self.assertRaises(ValueError):intervene.toggle("01",-1)
        with self.assertRaises(ValueError):intervene.checked(a,dict(a,prompt_ids=[70]),0,None)
    @unittest.skipUnless(importlib.util.find_spec("scipy"),"scipy")
    def test_control_fit(self):
        from workshop_lab.live.ink_repair import screen
        result=screen(self.engine,self.bank,self.a,self.b,axes=2,binary=1)
        self.assertTrue(result["meets_development_targets"])
        self.assertEqual(result["selected"]["missing"],[])
        self.assertTrue(.25<result["selected"]["spec"][0]<.75)
    def test_stored_gain(self):
        a=b=np.eye(2)
        c=np.diag([1.,1.25])
        w,info=q_repair.fit_factor(a,b,c,b,a[:1],a[1:])
        self.assertEqual(info["stored"]["protected"],0.)
        np.testing.assert_array_equal(w,c)
        np.testing.assert_array_equal(q_native.rounded(np.array([1.,3.,-7.])),[1,3,-7])
        with self.assertRaises(ValueError):q_native.asbf(np.array([np.inf]))
        with self.assertRaises(q_repair.FitRejected):
            q_repair.fit_factor(a,b,c,b,a[:1],a[1:],quantize=lambda x:x+.02)
        with self.assertRaises(q_repair.FitRejected):
            q_repair.fit_factor(a,b,c,b,a[:1],a[1:],quantize=np.round)
        with self.assertRaises(q_repair.FitRejected):q_repair.fit_factor(a,b,c,b,a[:1],a[:1])
    def test_factorial(self):
        parts=["small","large"]
        rows=[dict(parts=list(s),state="rival"if "large"in s else "correct",
                   prefix=[1,2],margin=2-4*("large"in s)+int("small"in s))for s in pinpoint.subsets(parts)]
        r=pinpoint.factors(parts,rows)
        self.assertEqual(r["first_rival_sets"],[["large"]])
        self.assertEqual(r["attribution"]["large"]["mean"],-4)
        rows[-1]["prefix"]=[0]
        with self.assertRaises(ValueError):pinpoint.factors(parts,rows)


@unittest.skipUnless(importlib.util.find_spec("torch"),"torch")
class Examples(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.p=Path(t.name)
    def test_feedback(self):
        from neuronkit.feedback_demo import demo
        with redirect_stdout(io.StringIO()):demo(self.p/"sample")
        r=load(self.p/"sample/feedback.json")
        self.assertGreater(r["feedback"]["second_entry_change"],0.)
        self.assertEqual(set(r),{"early","feedback","exchange","both"})
    @unittest.skipUnless(importlib.util.find_spec("safetensors"),"safetensors")
    def test_early_edit(self):
        import torch
        from neuronkit.experiment import trial
        from workshop_core.common import hashfile
        with redirect_stdout(io.StringIO()),torch.random.fork_rng(devices=[]):
            result=trial(self.p/"trial",True)
        self.assertTrue(result["rollback"])
        self.assertEqual(result["patch_sha256"],hashfile(self.p/"trial/trial.safetensors"))
        with self.assertRaises(FileExistsError):trial(self.p/"trial",False)
