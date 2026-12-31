"""Activation-space routing, fit constraints and per-row storage precision on custom dimensions."""
import importlib.util
import math
import tempfile
import unittest
from pathlib import Path
import numpy as np

from workshop_core.common import json_new
from workshop_lab.frontier import fullprobe,delta
from workshop_lab.flow import guard198
from workshop_lab.core import mixed_quant_export as packed


class Local(unittest.TestCase):
    def test_empty_cases_and_matched_answers(self):
        one=dict(id="one",group="math",kind="number",prompt="smallest prime",expected=2)
        second=dict(id="two",group="language",kind="text",prompt="acknowledge",expected=["yes","ok"])
        with tempfile.TemporaryDirectory()as tmp:
            def save(name,values,expected=2):
                rows=[dict(row,repeat=r,finish="stop",answer=s) for r in (1,2)
                      for row,s in zip((dict(one,expected=expected),second),values)]
                output=Path(tmp)/name
                json_new(output,dict(ports_sha="1",tokenizer_sha="2",engine_sha="3",suite_sha="4",loop_sha=name,
                                      repeats=2,answers=rows))
                return output
            p=save("parent",["3","ok"])
            q=save("current",["2.0","yes"])
            report=fullprobe.compare(p,q,cases=[one,second])
            for r in report["rounds"]:
                self.assertEqual([r["all"][k]for k in ("improvements","regressions","changed_correct")],[1,0,1])
            with self.assertRaises(ValueError):fullprobe.compare(p,save("changed",["3","yes"],3),cases=[one,second])
        self.assertEqual(len(fullprobe.benchmark()),60)
        truth=dict(id="memory",parents=["a","b"],truth=[0,1,2],original=[0,0,0],edited=[1,1,0],current=[0,1,2])
        m=guard198.metrics([truth],parents=["a","b"])
        self.assertEqual([m[k] for k in ("protected","kept","gained","lost","repaired")],[1,1,2,0,1])
        with self.assertRaises(ValueError):guard198.metrics([truth,truth])
        with self.assertRaises(ValueError):guard198.metrics([truth],parents=["b","a"])
        with self.assertRaises(ValueError):guard198.metrics([])

    def test_precise_blocks(self):
        one=b"abcd"
        d=delta.xor(one,b"0102")
        self.assertEqual(delta.xor(one,d),b"0102")
        with self.assertRaises(ValueError):delta.xor(one,b"1")
        x=np.zeros((3,31),np.float16)
        x[2]=np.arange(31)-15.
        q,s=packed.q8_codes(x,7)
        self.assertTrue(np.all(q[:2]==128))
        self.assertTrue(np.all(s>0))
        self.assertEqual(s.shape,(3,5))
        rebuilt=(q.astype("f")-128)*s.repeat(7,axis=1)[:,:31]
        np.testing.assert_allclose(x,rebuilt,atol=.061)
        self.assertEqual(packed.parse_layers(" 6 , 10 "),{6,10})

    def test_alias(self):
        from workshop_lab.core import tts_xray_opt
        from wsp_tools import tts_xray_opt as t
        self.assertIs(t.compare_audio,tts_xray_opt.compare_audio)
        self.assertGreater(tts_xray_opt.snr_db(np.arange(10,dtype="f"),np.arange(10,dtype="f")),100)


@unittest.skipUnless(importlib.util.find_spec("torch"),"PyTorch")
class Directions(unittest.TestCase):
    def test_codebook(self):
        import torch
        from workshop_lab.frontier import codebook
        classes=[dict(name=str(k),examples=[str(k)+"a",str(k)+"b"])for k in range(21)]
        self.assertEqual(len(codebook.validate(dict(classes=classes,prefixes=["route "]))),21)
        codes=list("abcdeghijkl")
        self.assertEqual(codebook.code_order(codes[::-1],len(codes),alphabet=codes),list(range(len(codes)))[::-1])
        self.assertEqual(codebook.code_order("312",3),[1,2,0])
        class Enc(torch.nn.Module):
            def forward(self,input_ids,attention_mask):
                return (torch.nn.functional.one_hot(input_ids,4).float(),)
        def tok(t,**kwargs):
            return dict(input_ids=torch.tensor([[1,1,0],[0,2,3]]),attention_mask=torch.tensor([[1,1,0],[0,1,1]]))
        _,_,h=codebook.encode(Enc(),tok,["one","two"])
        torch.testing.assert_close(h,torch.tensor([[0.,1,0,0],[0.,0,2**-.5,2**-.5]]))

    def test_two_directions(self):
        import torch
        from workshop_lab.frontier import atlas
        z=torch.tensor([2,1,0])
        slopes=torch.tensor([[-1,0],[0,1],[2,1]])
        for rows in ([0,1,2],[0,1]):
            local=slopes[rows]
            planes=atlas.constraints(z,local,2,rows)
            for x,y in [(0.,0.),(1.,.4),(1.,1.8),(1.5,.2)]:
                out=z.double()
                out[rows]+=local.double()@torch.tensor([x,y],dtype=torch.double)
                self.assertAlmostEqual(atlas.margin(planes,x,y),float(out[2]-out[:2].max()))
            for x,y in atlas.region(planes):
                self.assertGreaterEqual(atlas.margin(planes,x,y),-1e-8)

    def test_live_and_logit_changes(self):
        import torch
        from torch import nn
        from workshop_lab.frontier import play,route_demo
        model=nn.Sequential(nn.Linear(5,9,bias=True)).eval()
        a,b=torch.randn(2,5),torch.randn(3,2)
        rows=[6,0,4]
        x=torch.randn(4,6,5)
        before=model(x)
        adjusted=route_demo.change_rows(model,rows,a,b,path="0")
        calculated=play.apply_rows(x,before,rows,(b@a).expand(len(x),3,5))
        torch.testing.assert_close(adjusted(x),calculated,rtol=1e-5,atol=1e-6)
        torch.testing.assert_close(model(x),before,rtol=0,atol=0)

    def test_basis_and_rank(self):
        import torch
        from torch.nn.functional import linear,gelu
        from workshop_lab.frontier import precision2,voice_rank
        torch.manual_seed(330)
        q=torch.linalg.qr(torch.randn(17,3,dtype=torch.double))[0]
        v=torch.randn(4,17,dtype=torch.double)
        clean=(v-v@q@q.T).to(torch.bfloat16)
        stored=clean.clone()
        adjusted,report=precision2.repair(clean,q,budget=.04,steps=6)
        self.assertEqual(adjusted.dtype,clean.dtype)
        self.assertLessEqual(report["after"],report["before"]+1e-10)
        self.assertLessEqual(report["max_row_drift"],.04)
        self.assertTrue(torch.equal(stored,clean))
        state=dict(w=torch.randn(11,9),b=torch.randn(11),final=torch.randn(5,11),scores=torch.randn(5))
        x=torch.randn(8,9)
        mid=x.mean(dim=0)
        for size in (3,11):
            result=voice_rank.candidate(state,torch.eye(11),mid,size,first=("w","b"))
            w,b=voice_rank.materialize(result)
            torch.testing.assert_close(linear(mid,w,b),linear(mid,state["w"],state["b"]))
            direct=linear(gelu(linear(x,w,b)),state["final"],state["scores"])
            built=voice_rank.predict(state,result,x,last=("final","scores"))
            torch.testing.assert_close(built,direct,rtol=1e-5,atol=5e-6)

    def test_temporal(self):
        import torch
        from workshop_lab.flow import fit_clock198,time198
        from workshop_lab.frontier import scale
        for n,d in ((3,11),(15,5)):
            x=torch.randn(n,d)
            y=torch.randn(n,4)
            primal=scale.solve(x,y,.15)
            dual=torch.linalg.solve(x.double().T@x.double()+.15*torch.eye(d,dtype=torch.double),
                                    x.double().T@y.double()).float()
            torch.testing.assert_close(primal,dual)
        model=time198.Chronology(width=4,channels=2)
        x=torch.eye(8)[:3]
        with torch.no_grad():model.order.weight.copy_(fit_clock198.ridge(x,torch.eye(3),.01))
        self.assertEqual(fit_clock198.classify(model,x,torch.arange(3))["correct"],3)

    @unittest.skipUnless(importlib.util.find_spec("scipy"),"SciPy")
    def test_language_and_phase(self):
        import torch
        from workshop_lab.frontier import constraints,phase,dispatch
        n=11
        def features(rate):
            return dict(y=torch.arange(-1,n), e6=rate*torch.eye(n+1),
                        x=rate*torch.eye(2).expand(n+1,2,2).contiguous(),
                        logits=torch.zeros(n+1,2,n+1),other=torch.zeros(n+1,2))
        fit=features(1.)
        val=features(.95)
        w,report=phase.factorized(fit,val)
        self.assertEqual(report["selection"]["correct"],n)
        self.assertEqual(report["gate"]["hits"],n)
        self.assertFalse(bool(constraints.activation(w,val)[0]))
        self.assertTrue(bool(constraints.activation(dispatch.route_state(w),val).all()))
