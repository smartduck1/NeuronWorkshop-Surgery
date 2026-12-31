"""Direct projections, acoustic front ends, paired checks and scoped ablation on a new model."""
from __future__ import annotations
import importlib.util
import unittest
import numpy as np
from workshop_lab.synthesis import abstain
from workshop_lab.paths import impact193
from workshop_lab.joint import listen192,compare192


class Witness(unittest.TestCase):
    def test_languages(self):
        self.assertFalse(listen192.grade(dict(text="東京"),"北京")["exact"])
        self.assertFalse(listen192.grade(dict(text="고양이"),"")["exact"])
        self.assertTrue(listen192.grade(dict(text="Κόσμος"),"κόΣΜΟΣ")["exact"])
        self.assertEqual(compare192.score(compare192.normalize("17 west"),["seventeen","west"]),0)
        with self.assertRaises(ValueError):listen192.grade(dict(text="!!"),"")

    def test_abstention(self):
        policy=dict(model="a",quantile=.25,minimum=dict(voice=0.))
        self.assertIsNone(abstain.decide(policy,"a","voice",[1.,1.],0))
        self.assertEqual(abstain.decide(policy,"a","voice",[1.,2.,0.],1),1)
        self.assertIsNone(abstain.decide(policy,"a","voice",[1.,2.,0.],0))

    def test_prioritize(self):
        rng=np.random.default_rng(883)
        x=rng.uniform(.01,1,(60,6))
        y=(x+2*x*x).sum(axis=1)
        d=impact193.fit(3,x[:20],y[:20],calibration=(x[20:40],y[20:40]))
        rows=[impact193.bounds(d,3,v)for v in x[40:]]
        self.assertTrue(all(0<=v["low"]<=v["prediction"]<=v["high"]for v in rows))
        self.assertEqual(rows[0]["calibration"],20)
        with self.assertRaises(ValueError):impact193.forecast(d,3,[-1.]*6)
        with self.assertRaises(ValueError):impact193.forecast(d,4,x[55])


@unittest.skipUnless(importlib.util.find_spec("torch"),"Torch")
class Grafts(unittest.TestCase):
    def test_tied_projection_solution(self):
        import torch
        from workshop_lab.joint.repair192 import compensate
        a=torch.tensor([[1.,2.,0.],[2.,4.,0.]])
        b=a*1.25
        partner=torch.eye(3)
        result,summary=compensate(a,b,partner)
        self.assertEqual(summary["rank"],1)
        self.assertLess(summary["after"],1e-6)
        torch.testing.assert_close(b@result,a@partner,atol=1e-6,rtol=1e-6)
        torch.testing.assert_close(partner,torch.eye(3))
        with self.assertRaises(ValueError):compensate(a,b,partner,limit=.0001)
        with self.assertRaises(ValueError):compensate(a,torch.eye(2,3)*torch.tensor([[1],[0]]),partner)

    def test_multiple_responses(self):
        import torch
        from workshop_lab.graft import fit200,probe200,splice200,trial200
        module=torch.nn.Sequential(torch.nn.Linear(7,11),torch.nn.GELU(),torch.nn.Linear(11,7)).eval()
        self.assertEqual(len(splice200.refs(module)),2)
        self.assertIs(splice200.refs(module,names=["2.bias"])[0],module[2].bias)
        torch.manual_seed(18)
        x=torch.randn(3,7)
        self.assertAlmostEqual(float(fit200.activations(module,x).detach()),float(module(x).norm(dim=1).median().detach()))
        y=torch.eye(3)
        decoder=probe200.decoder(x,y,.01)
        self.assertEqual(splice200.rank(x@decoder,y),1.)
        ids=torch.tensor([11,12,13])
        truth=dict(dev_target=torch.arange(3).repeat(4))
        pred=dict(first=torch.tensor([11,11,13]).repeat(4),second=torch.tensor([11,12,13]).repeat(4))
        report=trial200.metric(truth,ids,pred,split="dev",width=3)
        self.assertEqual(report["second"]["pairs"],4)
        pairs=trial200.paired(pred,truth,ids,split="dev",width=3,comparisons=[("second","first")],repeats=16)
        self.assertEqual(pairs["second vs first"]["wins"],4)
        self.assertEqual(report["first"]["classes"],[4,0,4])

    def test_quiet_bank_and_restore(self):
        import torch
        from workshop_lab.synthesis.melded import quiet
        a=torch.nn.Linear(3,3,bias=False).eval()
        b=torch.nn.Linear(3,3,bias=False).eval()
        with torch.no_grad():
            a.weight.copy_(torch.eye(3))
            b.weight.copy_(-torch.eye(3))
        x=torch.tensor([[1.,0.,1.],[-1.,0.,1.]])
        self.assertNotIn("forward",vars(b))
        with self.assertRaisesRegex(RuntimeError,"cancel"):
            with quiet(b,1,original=a,gate=lambda m,t:t[:,:1]):
                y=b(x)
                torch.testing.assert_close(y,torch.stack((-x[0],x[1])))
                raise RuntimeError("cancel")
        self.assertNotIn("forward",vars(b))
        torch.testing.assert_close(b(x),-x)

    def test_audio_likelihoods(self):
        import torch
        from workshop_lab.studio import hear194,repair194
        y=torch.tensor([1,0,2,1,0,2])
        x=torch.eye(3)[y]
        calibrated=hear194.corrected(x,hear194.calibrate(x.roll(1,0),y.roll(1,0)))
        self.assertEqual(hear194.summary(calibrated,y)["by_style"],[2,2,2])
        with self.assertRaises(ValueError):hear194.calibrate(x)
        initial=torch.zeros_like(x)
        step,trace=repair194.protect(x,initial,y,torch.ones_like(y,dtype=torch.bool))
        self.assertEqual(trace[-1],0)
        self.assertTrue(torch.equal((x@step).argmax(1),y))
        with self.assertRaises(ValueError):repair194.protect(torch.ones_like(x),initial,y,torch.ones_like(y,dtype=torch.bool))

    @unittest.skipUnless(importlib.util.find_spec("scipy"),"SciPy")
    def test_reference_features(self):
        import torch
        from workshop_lab.synthesis import teacher,media
        from workshop_lab.joint import scan192
        for n in (115,1400):
            samples=np.cos(np.arange(n,dtype=float)*.336)
            x=torch.from_numpy(samples)
            for cfg in (dict(window=256,hop=58,bins=7),{}):
                expected=teacher.features(samples,**cfg)
                got=media.spectrogram(x[None],**cfg)
                np.testing.assert_allclose(got.flatten(),expected.ravel(),rtol=1e-8,atol=1e-9)
            self.assertEqual(scan192.distance(x,x)["spectral"],0.)
            self.assertGreater(scan192.distance(x,torch.cat([x,x]))["spectral"],0.)
        with self.assertRaises(ValueError):scan192.distance(x*0,x)

    @unittest.skipUnless(importlib.util.find_spec("PIL"),"Pillow")
    def test_one_channel(self):
        import torch
        from workshop_lab.paths.paint193 import pixels,encoder,decoder
        dims=dict(channels=1,width=5,latent=3,levels=2)
        x=torch.rand(2,1,32,44)
        y=decoder(**dims)(encoder(**dims)(x))
        self.assertEqual(y.shape,x.shape)
        self.assertEqual(pixels(y[0]).size,(44,32))
