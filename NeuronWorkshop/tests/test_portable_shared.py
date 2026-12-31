"""Test connectivity and checkpoint behavior. These are architectural controls, not quality claims."""
from __future__ import annotations
import importlib.util
from pathlib import Path
import tempfile
import unittest
import numpy as np


@unittest.skipUnless(importlib.util.find_spec("torch"),"PyTorch")
class Shared(unittest.TestCase):
    def setUp(self):
        import torch
        from torch import nn
        from workshop_lab.world.layout import Layout
        from wsp_tools.wsp_live_surgery import LiveChain
        torch.manual_seed(208)
        self.layout=Layout(channels=1,frames=7,horizon=2,maps=3,bins=7,grid=(5,7),spectrum=(12,15))
        self.host=nn.Sequential(nn.Linear(19,31),nn.GELU(),nn.Linear(31,19))
        self.net=LiveChain.rollout(self.host,width=19,layout=self.layout,window=80,query_chunk=13).eval()
        self.x=torch.randint(256,(2,6,21,33,1))
        self.y=torch.randn(2,1201)
        self.kw=dict(video=self.x,audio=self.y)

    def test_temporal_consistency_and_control(self):
        import torch
        from workshop_lab.world.future197 import context
        from workshop_lab.world.fall197 import to_wave
        net=self.net
        with torch.inference_mode():
            m,t=context(net.shared,net.spatial,net.temporal,self.x)
            self.assertEqual(m.shape,(2,3,5,7))
            self.assertEqual(t.shape,(2,14))
            complete=net(**self.kw,return_steps=True)
            muted=net(**self.kw,mode="no_sound")
            feedback=net(**self.kw,mode="no_feedback",return_steps=True)
            changed=net(**self.kw,mode="shuffle_sound")
            fresh=net(self.x)
            torch.testing.assert_close(muted["frames"],fresh["frames"],rtol=0,atol=0)
            torch.testing.assert_close(complete["steps"][0]["log_spectrum"],
                                       feedback["steps"][0]["log_spectrum"],rtol=0,atol=0)
            self.assertGreater(float((changed["frames"]-complete["frames"]).abs().amax()),1e-8)
            self.assertGreater(float((complete["log_spectrum"]-feedback["log_spectrum"]).abs().amax()),1e-8)
            self.assertEqual(complete["frames"].shape,(2,2,21,33,1))
            for state in complete["steps"]:
                torch.testing.assert_close(state["weights"].sum(-1),torch.ones(2,2,21,33))
            wave=to_wave(complete["log_spectrum"],window_size=120,hop=44,length=816,iterations=2)
            self.assertTrue(torch.isfinite(wave).all())
            self.assertEqual(wave.shape,(2,816))
            with self.assertRaises(ValueError):net(self.x[:1],self.y[:1],mode="shuffle_sound")
            with self.assertRaises(ValueError):net(self.x,steps=0)
            with self.assertRaises(ValueError):net(self.x.expand(-1,-1,-1,-1,3))
            with self.assertRaises(ValueError):to_wave(complete["log_spectrum"],iterations=0)

    def test_shared_gradients(self):
        import torch
        net=self.net
        video=self.x.float().requires_grad_()
        audio=self.y.clone().requires_grad_()
        values=net(video,audio)
        W=net.shared[0].weight
        picture=values["frames"].square().mean()
        sound=values["log_spectrum"].square().mean()
        pv,pw=torch.autograd.grad(picture,(audio,W),retain_graph=True)
        sv,sw=torch.autograd.grad(sound,(video,W))
        for a in [pv,pw,sv,sw]:
            self.assertTrue(bool(torch.isfinite(a).all() and a.norm()>0))
        self.assertTrue(((pw!=0)&(sw!=0)).any())
        self.assertEqual(sum(v.data_ptr()==W.data_ptr()for v in net.state_dict().values()),1)
        self.assertIsNot(net.shared,self.host)

    @unittest.skipUnless(importlib.util.find_spec("safetensors"),"SafeTensors")
    def test_shared_native_bake(self):
        import torch
        import copy
        import json
        from safetensors.torch import save_file,load_file
        from workshop_lab.world.recurrent import SharedRollout
        from workshop_core import Project
        from workshop_core.history import undo
        from wsp_tools.wsp_live_surgery import LiveChain
        with tempfile.TemporaryDirectory()as tmp:
            root=Path(tmp)
            origin=root/"coupled.safetensors"
            save_file(self.net.state_dict(),origin)
            cfg=json.loads(json.dumps(self.net.configuration()))
            before=copy.deepcopy(self.net)
            with torch.no_grad():
                ref=before(**self.kw)
                self.net.shared[0].weight[3,8].add_(.3)
                expected=self.net(**self.kw)
            project=Project(origin,root/"history")
            revision=LiveChain.capture_edit(project,before,self.net)
            self.assertEqual([z["name"]for z in project.ledger.read(revision)["changes"]],["shared.0.weight"])
            project.bake(revision,root/"export",weights_only=True)
            reopened=SharedRollout(self.host,**cfg).eval()
            reopened.load_state_dict(load_file(root/"export"/"model"/origin.name))
            with torch.no_grad():actual=reopened(**self.kw)
            for name in ["frames","log_spectrum","hidden"]:
                self.assertFalse(torch.equal(expected[name],ref[name]))
                torch.testing.assert_close(actual[name],expected[name],atol=0,rtol=0)
            undo(root/"export",root/"history",root/"recovered")
            self.assertEqual(next((root/"recovered").rglob(origin.name)).read_bytes(),origin.read_bytes())
