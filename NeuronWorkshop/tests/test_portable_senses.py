"""Interface, gradient and isolation tests on synthetic data. No claim of trained sensory skill."""
import unittest
import importlib.util as util
import numpy as np
import types
from pathlib import Path

ready=all(util.find_spec(n) for n in ("torch","scipy"))
if ready:
    import torch
    import torch.nn as nn


@unittest.skipUnless(ready,"torch/scipy extras")
class Multisensory(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(173)

    def test_shared_gradient_through_unrelated_block(self):
        from workshop_lab.mind.inner195 import Inner
        from workshop_lab.senses.ears196 import Hearing
        from workshop_lab.senses.links196 import Turn
        from workshop_lab.world.fall197 import Fall,to_wave
        from workshop_lab.world.live197 import Motion
        from workshop_lab.world.games197 import Game
        from workshop_lab.world.plan197 import Planner
        from workshop_lab.flow.time198 import Chronology,Routed
        from workshop_lab.senses.cortex196 import Exchange
        width=17
        core=nn.Sequential(nn.Linear(width,23),nn.GELU(),nn.Linear(23,width))
        visual=Inner(torch.zeros(width*4),objects=2,width=width,channels=2,output_size=(32,48))
        args=(core,torch.randn(3,width*4),torch.randn(3,2,2,9,9),torch.ones(3,2),torch.zeros(3,2,2))
        plan,frames,latents=visual(*args)
        swapped=visual(*args,mode="shuffled")[0]
        self.assertEqual(tuple(plan.shape),(3,3,2,2))
        self.assertEqual(tuple(frames[-1].shape),(3,2,32,48))
        torch.testing.assert_close(plan[:,0],swapped[:,0])
        self.assertFalse(torch.equal(plan[:,-1],swapped[:,-1]))
        hear=Hearing(width=width,input_width=13,labels=5).eval()
        belief,motor=hear(core,torch.randn(3,13))
        self.assertEqual(tuple(belief.shape),(3,5))
        transform=Turn(width=width)(core,motor)
        self.assertEqual(tuple(transform.shape),(3,3,3))
        torch.testing.assert_close(torch.linalg.det(transform),torch.ones(3),rtol=1e-4,atol=1e-5)
        fall=Fall(width=width).eval()
        spec,motion,energy=fall(core,torch.randint(256,(2,7,24,40,3)))
        waveform=to_wave(spec.detach(),iterations=2)
        self.assertTrue(torch.isfinite(waveform).all())
        self.assertEqual(len(motion),2)
        logits=Motion(width=width)(core,torch.randn(2,5,48,64))
        self.assertEqual(tuple(logits.shape),(2,192))
        game=Game("cube")
        value=Planner(game,width=width)(core,torch.tensor(game.goal)[None])
        for outputs in [plan,belief,transform,spec,logits,value]:
            grad=torch.autograd.grad(outputs.sum(),core[0].weight,retain_graph=True)[0]
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.abs().sum(),0)
        hidden=torch.randn(2,3,width)
        route=Routed(Exchange(width=width),Chronology(width=width))
        updated=route(hidden,torch.randn(2,46))
        torch.testing.assert_close(updated[:,:2],hidden[:,:2])
        self.assertFalse(torch.equal(updated[:,-1],hidden[:,-1]))

    def test_transfer_unequal_inputs_and_outputs(self):
        from workshop_lab.synthesis.transfer import fit
        from workshop_lab.synthesis.surgery import cycle,collapse,writable
        y=torch.randn(64,7)
        x=y[:,:5]
        a=torch.randn(4,5)
        projection=torch.randn(3,4)
        target=torch.nn.functional.pad(projection@a,(0,2))
        base=target*.91
        ids=np.arange(len(x))
        rows=dict(source=x,host=y,source_ids=ids,host_ids=ids,protected=torch.eye(7)[5:],
                  holdout=ids%3==0,output_map=projection)
        changed,report=fit(a,base,rows,limit=.2)
        self.assertTrue(report["accepted"],report)
        self.assertEqual(report["gains"],22)
        self.assertEqual(report["losses"],0)
        self.assertTrue(torch.equal(changed[:,5:],base[:,5:]))
        with self.assertRaisesRegex(ValueError,"unpaired"):
            fit(a,base,dict(rows,host_ids=ids[::-1]))
        self.assertTrue(collapse(x,torch.zeros_like(x))["blocked"])
        self.assertEqual(cycle(lambda v:-v,x)[1],"cycle")
        anchors=torch.eye(7)[4:5]*1e-9
        self.assertTrue(torch.all(writable(y,anchors)[:,4]==0))

    def test_element_not_tied_to_block_number(self):
        from workshop_lab.paths.paths193 import WeightEdit
        m=nn.Sequential(*[nn.Linear(2,3)for _ in range(39)])
        for j in (0,38):
            edit=WeightEdit.parse(f"{j},1,1,0.03")
            value,diff=edit.value(m,path="{layer}")
            self.assertAlmostEqual(diff.item(),.03,places=6)
            self.assertFalse(value.requires_grad)
        with self.assertRaises(ValueError):WeightEdit(0,3,1,.01).value(m[0].weight)

    def test_independent_puzzle_replay(self):
        from workshop_lab.world.games197 import Game,step_independent
        from workshop_lab.world.plan197 import replay,solve
        for key in ["cube","lights","slide"]:
            g=Game(key)
            neighbors,legal=g.next(g.goal[None])
            for j in np.flatnonzero(legal[0]):
                acted=step_independent(key,g.goal.tolist(),g.moves[j])
                np.testing.assert_array_equal(neighbors[0,j],acted)
            start=neighbors[0,np.flatnonzero(legal[0])[0]]
            path,n=solve(g,start,lambda v:g.heuristic(v),width=8)
            self.assertGreaterEqual(n,1)
            np.testing.assert_array_equal(replay(g,start,path)[-1],g.goal)

    def test_music_codes_and_reverse_likelihood(self):
        from workshop_lab.studio.music194 import sample,listen
        class Dec(nn.Module):
            def __init__(self):
                super().__init__()
                self.config=types.SimpleNamespace(num_codebooks=2,pad_token_id=7,hidden_size=8)
                self.proj=nn.Linear(8,7)
                self.embedding=nn.Embedding(8,7)
            def forward(self,input_ids,encoder_hidden_states,use_cache=False):
                logits=self.proj(encoder_hidden_states).repeat_interleave(2,0)+.05*self.embedding(input_ids)
                return types.SimpleNamespace(logits=logits)
        class Codec:
            def decode(self,codes,length):
                return types.SimpleNamespace(audio_values=codes[0].float().mean(1,keepdim=True))
        h=torch.randn(4,8)
        parts=(Dec(),Codec(),torch.eye(8),torch.eye(8))
        sound,codes=sample(parts,h,7,43,top_k=1,cfg=1)
        self.assertEqual(tuple(codes.shape),(4,2,7))
        self.assertTrue(torch.equal(sample(parts,h,7,43,top_k=1,cfg=1)[0],sound))
        scores=listen(parts,h,codes)
        self.assertEqual(tuple(scores.shape),(4,4))
        torch.testing.assert_close(scores,listen(parts,h,codes,batch=1))
        torch.testing.assert_close(scores[:,[3,2,1,0]],listen(parts,h.flip(0),codes))
        self.assertGreater(scores.diag().mean(),scores.mean())

    def test_interrupt_and_flush(self):
        from workshop_lab.flow.voicegate198 import Segmenter,VoiceGate,state_vector
        class Detector(nn.Module):
            def forward(self,t,state):
                return t.mean(1),None
        s=Segmenter(Detector(),start=2,lead=3,stop=2)
        w=np.ones(12,dtype="f")
        self.assertEqual(s.push(w)[0],None)
        self.assertEqual(s.push(w)[0],"start")
        w.fill(0)
        s.push(w)
        evt,buf=s.push(w)
        self.assertEqual(evt,"end")
        self.assertEqual(buf[:24].sum(),24)
        self.assertIsNone(s.flush())
        s.push(w+1)
        s.push(w+1)
        self.assertEqual(len(s.flush()),24)
        y,state=VoiceGate()(torch.randn(2,512))
        self.assertEqual(tuple(state_vector(y,state).shape),(2,257))
        self.assertTrue(torch.isfinite(y).all())

    def test_numeracy(self):
        from workshop_lab.flow.numbers198 import Numeracy,render_digits,parse
        net=Numeracy()
        self.assertEqual(render_digits(net,(127,"*",49)),"6223")
        self.assertEqual(render_digits(net,(29,"%",5)),"4")
        self.assertIsNone(parse("9 / 0"))
        self.assertEqual(parse("seventeen plus forty"),(17,"+",40))


class Imports(unittest.TestCase):
    @unittest.skipUnless(all(util.find_spec(k)for k in ("rapidfuzz","soundfile","scipy","torch","safetensors","onnx","onnxruntime","PIL","zstandard","cv2","sklearn","gguf","transformers")),"lab extras")
    def test_public_lab_exports(self):
        from importlib import import_module
        count=0
        for p in (Path(__file__).resolve().parents[1]/"workshop_lab").rglob("*.py"):
            if p.name=="__init__.py":continue
            name=".".join(p.relative_to(Path(__file__).resolve().parents[1]).with_suffix("").parts)
            with self.subTest(name=name):
                mod=import_module(name)
                for attr in getattr(mod,"__all__",()):self.assertTrue(hasattr(mod,attr))
                count+=1
        self.assertGreaterEqual(count,150)
