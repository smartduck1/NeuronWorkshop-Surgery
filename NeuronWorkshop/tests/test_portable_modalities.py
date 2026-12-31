"""Check native routing, anchor responses after storage, and the sensory training fixtures."""
from __future__ import annotations

import importlib.util
import unittest
import numpy as np

@unittest.skipUnless(importlib.util.find_spec("torch"),"Torch")
class Modalities(unittest.TestCase):
    def test_feasible_storage_and_rounding(self):
        import torch
        from workshop_lab.senses import intervene196
        from workshop_lab.world import least197,rescue197
        weight=torch.eye(3,dtype=torch.float16)
        keep=torch.eye(3)[:1]
        x=torch.eye(3)[1:2]
        y=torch.tensor([[.25,1.,0.]])
        change,report=intervene196.protected_edit(weight,x,y,keep,ridge=.001)
        actual=(weight+change).double()-weight.double()
        self.assertLess(report["fit_after"],report["fit_before"])
        self.assertEqual(report["max_anchor_drift"],0.)
        self.assertEqual(report["fit_after"],float((y.double()-x.double()@(weight.double()+actual).T).square().mean()))
        layer=torch.nn.Linear(3,3,bias=False,dtype=torch.float16).requires_grad_(False)
        layer.weight.copy_(weight)
        with self.assertRaises(RuntimeError):
            with intervene196.temporary(layer,"weight",change):
                torch.testing.assert_close(layer.weight,weight+change)
                raise RuntimeError("trial failed")
        self.assertTrue(torch.equal(layer.weight,weight))
        with self.assertRaises(ValueError):
            intervene196.protected_edit(weight,x,y,x,ridge=.001)
        delta=torch.full_like(weight,.25)
        near,measures=rescue197.constrained(delta,keep,x,base=weight)
        least,err=least197.minimum(delta,keep,x,base=weight)
        self.assertEqual(err,0.)
        self.assertTrue(measures["stored"])
        self.assertLess(float(least.norm()),float(near.norm()))
        for value in (near,least):
            torch.testing.assert_close(value[:,0],torch.zeros(3,dtype=value.dtype))
            torch.testing.assert_close(value[:,1],delta[:,1])
        with self.assertRaises(ValueError):rescue197.constrained(delta,keep,keep,base=weight)

    def test_projection_and_field(self):
        import torch
        from workshop_lab.prism import bridge199,field199,optic199
        from workshop_lab.mind.thought195 import Thought
        torch.manual_seed(23)
        for n,d in ((9,4),(4,9)):
            x=torch.randn(n,d)
            y=x@torch.randn(d,3)+.2
            w,b=bridge199.linear(x,y,1e-6)
            torch.testing.assert_close(x@w.T+b,y,rtol=1e-4,atol=1e-5)
        field=field199.Field(conditions=13,channels=2)
        image=field.render(torch.ones(13),w=17,h=31)
        self.assertEqual(image.shape,(2,31,17))
        optic=optic199.Optic(channels=2,features=7)
        z,attention=optic(torch.stack((image,1-image)))
        torch.testing.assert_close(attention.sum(-1),torch.ones(2,5))
        model=Thought(width=13,visual_width=35)
        hidden=torch.randn(2,4,13)
        result=model(hidden,z.flatten(1))
        torch.testing.assert_close(result[:,:-1],hidden[:,:-1])
        gradient=torch.autograd.grad(result[:,-1].square().mean(),optic.value.weight)[0]
        self.assertGreater(float(gradient.norm()),0.)
        xy=torch.zeros(2,2,requires_grad=True)
        score=field(xy,torch.zeros(2,13))
        self.assertTrue(torch.isfinite(torch.autograd.grad(score.sum(),xy)[0]).all())

    def test_cube_fixture_and_impact(self):
        import torch
        from workshop_lab.senses import fit_exchange196,fit_eye196,fit_sound196,fit_turn196,loop196,surface196
        from workshop_lab.senses.cortex196 import Exchange,compose
        torch.manual_seed(29)
        pose=fit_eye196.random_pose(3)
        torch.testing.assert_close(torch.linalg.det(pose),torch.ones(3),rtol=2e-5,atol=1e-6)
        self.assertLess(float(fit_turn196.angles(pose,pose).max()),1e-3)
        controls=fit_turn196.commands(3)
        atlas=surface196.Material(styles=2).atlas(9)
        rgb,faces=surface196.paint(pose,atlas,torch.tensor([0,1,0]),side=21,labels=True)
        self.assertEqual(rgb.shape,(3,3,21,21))
        self.assertTrue(torch.equal(faces[:,10,10],fit_exchange196.leading(pose)))
        model=loop196.Impact(width=17,samples=512)
        shared=torch.nn.Linear(17,17)
        e=torch.tensor([.3,.7,.9])
        sound=model(shared,pose,controls,e)
        target=fit_sound196.impulse(pose,controls,e,rate=16000,samples=512)
        loss=(sound-target).square().mean()
        self.assertGreater(float(torch.autograd.grad(loss,shared.weight)[0].norm()),0)
        body=Exchange(width=17,payload_width=23)
        x=torch.randn(3,11,17)
        mixed=body(x,compose(pose,pose,torch.randn(3,5)))
        self.assertEqual(mixed.shape,x.shape)
        self.assertFalse(torch.equal(x[:,-1],mixed[:,-1]))

    @unittest.skipUnless(importlib.util.find_spec("scipy"),"SciPy")
    def test_audio_shapes_and_margins(self):
        import torch
        from workshop_lab.senses import ears196
        from workshop_lab.mind.measure195 import margins
        signals=torch.randn(3,241)
        def custom(net,z):
            yield net(z.transpose(1,2))
        v=ears196.acoustic(torch.nn.Linear(5,11),torch.ones(5,33),signals,forward=custom,hop=13)
        self.assertEqual(v.shape,(3,22))
        self.assertTrue(torch.isfinite(v).all())
        self.assertEqual(ears196.window(np.ones(8),length=7,offset=2).sum(),5)
        field=np.zeros((15,31,3),dtype=np.float32)
        field[3:12,1:7]=1
        self.assertEqual(margins(field,pixels=30,threshold=.5),[1,24,3,3])
