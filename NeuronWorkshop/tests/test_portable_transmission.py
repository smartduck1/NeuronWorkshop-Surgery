"""Challenge stored-weight predictors with cases that defeat shape or cosine checks."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from workshop_core import Project
from workshop_core.transmission import LinearMap,route


class Paths(unittest.TestCase):
    def test_two_compatible_pairs_can_cancel(self):
        from wsp_tools.wsp_live_surgery import LiveChain
        with tempfile.TemporaryDirectory()as root:
            p=Path(root)
            np.savez(p/"a.npz",x=[[1.],[0.]],relay=np.eye(2),read=[[0.,1.]])
            j=Project(p/"a.npz",p/"history")
            plan=dict(maps={n:dict(weight=n)for n in ["x","relay","read"]},
                      routes=[["x","relay","read"]])
            rows=LiveChain.trace_transmission(j,"base",plan)["routes"][0]["steps"]
            self.assertEqual(rows[1]["pair"]["energy_fraction"],1)
            self.assertGreater(rows[2]["pair"]["energy_fraction"],.49)
            self.assertTrue(rows[2]["zero_on_path"])
            rev=j.stage(dict(edits=[dict(op="set",target="relay",slice=[1,0],value=.125)]))
            out=LiveChain.trace_transmission(j,rev,plan)["routes"][0]["final"]
            self.assertAlmostEqual(out["prefix_frobenius"],.125,places=14)
            self.assertAlmostEqual(out["log2_frobenius"],-3.,places=13)
            self.assertEqual(j.read("relay")[1,0],0.)
            with self.assertRaises(ValueError):LiveChain.trace_transmission(j,rev,plan,max_elements=2)

    def test_unequal_widths_and_ranks(self):
        rng=np.random.default_rng(872111)
        for n in range(30):
            left=rng.normal(size=(5+n%2,7))
            a=rng.normal(size=(n%4+1,left.shape[0]))
            b=rng.normal(size=(8,len(a)))
            c=rng.normal(size=(8,4))
            scale=(-1)**n*(n/30)
            maps=dict(x=LinearMap.dense(left),y=LinearMap.factored(b,a,gain=scale),
                      z=LinearMap.dense(c,transpose=True))
            report=route(maps,["x","y","z"])
            xy=scale*b@a@left
            expected=c.T@xy
            self.assertAlmostEqual(report["final"]["prefix_frobenius"],np.linalg.norm(expected),places=10)
            row=report["steps"][1]["pair"]
            self.assertAlmostEqual(row["composed_frobenius"],np.linalg.norm(xy),places=10)
            self.assertAlmostEqual(row["output_gain"],np.linalg.norm(xy)/np.linalg.norm(left),places=10)
            if scale:
                ratio=np.linalg.norm(xy)**2/(np.linalg.norm(left)**2*np.linalg.norm(scale*b@a)**2)
                self.assertAlmostEqual(row["isotropic_ratio"],len(left)*ratio,places=10)
                self.assertAlmostEqual(row["energy_fraction"],(np.linalg.norm(xy)/np.linalg.norm(left)/
                                         np.linalg.norm(scale*b@a,2))**2,places=10)
            else:self.assertIsNone(row["isotropic_ratio"])

    def test_late_collapse_and_overflow(self):
        for k in (-1,1):
            m=LinearMap.dense(np.eye(3)*2.**k)
            view=route(dict(a=m),["a"]*1200)
            self.assertIsNone(view["final"]["prefix_frobenius"])
            self.assertFalse(view["final"]["zero_on_path"])
            self.assertEqual(view["final"]["visit"],1200)
            self.assertAlmostEqual(view["final"]["log2_frobenius"],.5*np.log2(3)+1200*k,places=8)
        with self.assertRaises(ValueError):route(dict(a=m),["a","missing"])


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("safetensors"),
                     "Requires PyTorch and SafeTensors")
class Earlier(unittest.TestCase):
    def test_timing_no_identifier_shortcut(self):
        from wsp_tools.wsp_live_port import EphemeralTaskTimer
        t=EphemeralTaskTimer(model_id="inkling-like")
        self.assertEqual(t.soft_warn_s,EphemeralTaskTimer(model_id="unrelated").soft_warn_s)
        n=EphemeralTaskTimer.from_timings([1.,2.,5.],[.5,1.,100.],model_id="anything")
        self.assertEqual(n.soft_warn_s,.5*t.soft_warn_s)
        self.assertEqual(n.think_char_soft_cap,t.think_char_soft_cap)
        self.assertEqual(n.snapshot()["calibration"]["pairs"],3)
        a=t.format_beacon(0,3)
        rows=[dict(role="user",content=a+"\nKeep my text."),dict(role="system",content="Header\n"+a+"\nNotes"),
              dict(role="assistant",content=a),dict(role="system",content="prefix "+a+" suffix")]
        got,count=t.strip_expired_beacons(rows)
        self.assertEqual(count,1)
        self.assertEqual(got[1]["content"],"Header\nNotes")
        self.assertEqual(got[0],rows[0])
        self.assertEqual(got[2:],rows[2:])
        self.assertNotEqual(rows[1],got[1])
        for v in (0,-1,True,np.nan):
            with self.assertRaises(ValueError):EphemeralTaskTimer(seconds_scale=v)

    def test_controller_reuse_and_limits(self):
        import torch
        from wsp_tools.wsp_metacog import MetacogLoopController
        m=MetacogLoopController(slow_ratio=.7,fast_ratio=1.3)
        v=torch.ones(11)
        m.observe_pass(v)
        v.mul_(2)
        self.assertEqual(m.observe_pass(v)["rel_delta"],1)
        for _ in range(35):
            v.add_(.25)
            report=m.observe_pass(v)
        self.assertEqual(report["pass"],36)
        self.assertLessEqual(len(m._history),2)
        self.assertEqual(len(m._deltas),1)
        with self.assertRaises(ValueError):m.observe_pass(v[None])
        with self.assertRaises(ValueError):m.observe_pass(v*float("nan"))
        self.assertEqual(m.observe_pass(v)["pass"],37)
        m.reset_token()
        self.assertEqual(m.observe_pass(v[None])["pass"],0)
        bad=MetacogLoopController(controller=torch.nn.Linear(5,2))
        bad.observe_pass(v)
        with self.assertRaises(ValueError):bad.observe_pass(v)
        self.assertEqual(bad._passes,1)

    def test_scaled_adapters_and_direction_false_positive(self):
        from safetensors.torch import save_file
        import torch
        from wsp_tools.wsp_signal_tracer import SignalConnectionTracer
        with tempfile.TemporaryDirectory() as root:
            p=Path(root)
            sd={"write.lora_A.weight":torch.eye(2),"write.lora_B.weight":torch.diag(torch.tensor([100.,.00001])),
                "read.lora_A.weight":torch.tensor([[0.,1.]]),"read.lora_B.weight":torch.ones(1,1)}
            for scale in (0.,-2.,.001):
                path=p/(str(scale)+".safetensors")
                save_file(sd,path,metadata={"wsp_scales":json.dumps({"write":.25,"read":scale})})
                out=SignalConnectionTracer().trace_bundle(path,module_links=[("write","read")])
                wire=out["top_connected_wires"][0]
                self.assertAlmostEqual(wire["composed_frobenius"],abs(scale)*.25*.00001,places=10)
                self.assertEqual(wire["status"],"WEAK_ORPHAN")
                self.assertEqual(out["strong_wires"],0)
                if scale:
                    self.assertEqual(wire["top_sv_alignment"],1.)
                    self.assertLess(wire["energy_fraction"],1.e-10)
                else:self.assertEqual(wire["output_gain"],0.)
