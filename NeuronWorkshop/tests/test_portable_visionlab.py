"""Portable OCR checks and direct convolution reconstruction beyond the old crop size."""
from __future__ import annotations

import copy
import importlib.util
import unittest
import numpy as np
from workshop_lab.vision import counteraudit,evidence,fieldmap,gapcodec,text

class Words(unittest.TestCase):
    def test_bag(self):
        keys=text.grams("arbeitszimmer")
        table=np.tile(np.array([[-3,4]],dtype=np.int8),(len(keys),1))
        raw=text.tobytes(keys,["fr","de"],table)
        model=text.unpack(raw)
        self.assertEqual(text.score("Arbeitszimmer",model)["top"],"de")
        self.assertIsNone(text.score("34",model)["top"])
        with self.assertRaises(ValueError):text.unpack(raw[:-1])
        with self.assertRaises(ValueError):text.tobytes(keys,["fr","fr"],table)

    def test_equivalent_or_changed(self):
        c=dict(accept=["on foot","walking"],reject=["driving"])
        def r(s):return [evidence.rule_answer(c,s,str(i))for i in range(2)]
        for candidate,label in (("walking","equivalent"),("by foot","unresolved"),("driving","regression")):
            self.assertEqual(evidence.classify(r("on foot"),r(candidate),2)["status"],label)

    def test_location_and_numbers(self):
        a=[[110,0],[110,70],[100,70],[100,0]]
        b=[[10,0],[10,70],[0,70],[0,0]]
        truth=list(fieldmap.tokens("84.70",a))
        old=list(fieldmap.tokens("84.70",b))
        after=truth*2
        delta=counteraudit.changes(old,after,truth)
        self.assertEqual((delta["before"],delta["after"],delta["added_unconfirmed"]),(0,1,1))
        refs={"sample.jpeg":dict(words=[dict(text="84.70",box=a,group=1,category="total.total_price",role="value")])}
        sample=lambda rect:dict(lines=[[1,"84.70",1.0]],geometry=[rect],picked=1,ms=3)
        out=fieldmap.evaluate(refs,[dict(file="sample.jpeg",legacy=sample(b),new=sample(a))])
        self.assertEqual(out["summary"]["totals"]["gained"],1)

    @unittest.skipUnless(importlib.util.find_spec("rapidfuzz"),"RapidFuzz")
    def test_recovered_lines_and_aliases(self):
        from workshop_lab.vision import tillgrade,reconcile
        def block(s,conf,x):
            return reconcile.collect(dict(pred=[(s,conf)],boxes=[[(x,0),(x+40,0),(x+40,12),(x,12)]]),.1)
        orig=block("food",.95,0)
        proposed=block("12",.9,45)+block("30",.92,45)+block("test",.99,2)
        accepted=reconcile.fusion(orig,proposed)
        self.assertEqual([r[0]for r in accepted],["food","30"])
        self.assertEqual(reconcile.compare(["food 30"],orig,accepted)["numbers"]["gained"],1)
        t=dict(lines=[dict(text="TOTAL",role="heading/amount"),dict(text="35,01",role="field")],
               tgt="de",lang="en",control=False,aliases=dict(amount=["Summe","Betrag"]))
        page=dict(src="en",tgt="de",calls=1,original="TOTAL 35,01",translated="Summe 35,01",
                  blocks=[dict(source="TOTAL",translation="Summe",shown="")])
        audit=tillgrade.score(page,t)
        self.assertEqual((audit["translation_hits"],audit["shown_hits"],audit["off_canvas"]),(1,0,1))
        self.assertEqual(audit["delivered_missing"],0)

    def test_spacing_can_only_insert(self):
        s="M7 한글사이의공간"
        seq,_=gapcodec.vector(s)
        cut=np.zeros(len(seq))
        cut[4]=1
        self.assertEqual(gapcodec.apply(s,cut),"M7 한글 사이의공간")
        with self.assertRaises(ValueError):gapcodec.apply(s,cut[:5])


@unittest.skipUnless(importlib.util.find_spec("torch"),"PyTorch")
class Channels(unittest.TestCase):
    def test_ordinary_convolution(self):
        import torch
        import torch.nn as nn
        from workshop_lab.vision import channelpath as paths
        torch.manual_seed(29)
        a=nn.Sequential(nn.Conv2d(4,6,3,padding=1,groups=2,bias=True),nn.BatchNorm2d(6),nn.SiLU(),nn.Conv2d(6,2,1,bias=False)).eval()
        b=copy.deepcopy(a)
        with torch.no_grad():
            a[1].weight[2]=0.
            a[1].running_mean.uniform_()
            b[0].weight.add_(torch.randn_like(b[0].weight))
            b[0].bias.add_(.8)
            b[1].weight.normal_()
            b[1].running_mean.uniform_()
            b[1].running_var.uniform_(.4,2)
            b[-1].weight.neg_()
        x=torch.randn(4,4,23,32)
        for scale in [0.,.375,1.]:
            joint=paths.construct(a,b,scale)
            baked=paths.reconstruct(a,b,paths.gates(joint))
            self.assertFalse(paths.layers(baked))
            torch.testing.assert_close(joint(x),baked(x),atol=5e-6,rtol=2e-5)
            if scale in (0,1):
                torch.testing.assert_close(baked(x),(b if scale else a)(x),rtol=0,atol=0)
            pred=joint(x)
            pred.sum().backward()
            self.assertTrue(torch.isfinite(joint[0].alpha.grad).all())
        with self.assertRaises(ValueError):paths.construct(a,b.train(),.5)

    @unittest.skipUnless(importlib.util.find_spec("safetensors"),"SafeTensors")
    def test_channel_bake_reopen_and_recover(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from workshop_core import Project
        from workshop_core.history import undo
        from safetensors.torch import save_file,load_file
        from wsp_tools.wsp_live_surgery import LiveChain
        from workshop_lab.vision import channelpath
        import torch
        import torch.nn as nn
        model=nn.Sequential(nn.Conv2d(2,4,3,padding=1),nn.BatchNorm2d(4),nn.SiLU()).eval()
        donor=copy.deepcopy(model)
        with torch.no_grad():
            donor[0].weight.neg_()
            donor[1].bias.add_(.1)
        fractions={"0":torch.tensor([0.,.2,.8,1.])}
        actual=channelpath.reconstruct(model,donor,fractions)
        with TemporaryDirectory()as t:
            path=Path(t)
            source=path/"model.safetensors"
            save_file(model.state_dict(),source)
            j=Project(source,path/"trial")
            r=LiveChain.mix_channels(j,model,donor,fractions)
            export=path/"edition"
            j.bake(r,export,weights_only=True)
            native=copy.deepcopy(model)
            native.load_state_dict(load_file(export/"model"/source.name))
            x=torch.randn(3,2,5,8)
            torch.testing.assert_close(native(x),actual(x),atol=0,rtol=0)
            with self.assertRaises(ValueError):
                LiveChain.mix_channels(j,model,donor,fractions,parent=r)
            with self.assertRaises(ValueError):
                LiveChain.capture_edit(j,model,actual,validate=lambda pending:False)
            self.assertEqual(len(j.ledger.list()),1)
            undo(export,path/"trial",path/"original")
            restored=next((path/"original").rglob(source.name))
            self.assertEqual(restored.read_bytes(),source.read_bytes())

    def test_unusual_aspect_and_eval_mode(self):
        import torch
        from workshop_lab.vision import paperfit as paper,edittrace,recompose,channelpath
        model=paper.Paper((3,4,5,6))
        model.fine.eval()
        x=torch.randint(0,255,(4,27,59,8)).float()
        old=x.clone()
        rows=paper.evaluate(model,x,"cpu",batch=2)
        self.assertTrue(model.training and not model.fine.training)
        self.assertTrue(torch.equal(old,x))
        xy=tuple(x.shape[1:3])
        self.assertAlmostEqual(paper.summary(rows,shape=xy)["mae"],edittrace.paintloss(rows,"mae",shape=xy).mean())
        summary=recompose.losses("paper",rows[None].astype("d"),shape=xy)
        np.testing.assert_allclose(summary["all"][0],edittrace.paintloss(rows,"mae",shape=xy))
        model.eval()
        changed=copy.deepcopy(model)
        with torch.no_grad():
            changed.read.bias.add_(.25)
        mix=channelpath.construct(model,changed,.4)
        fixed=channelpath.reconstruct(model,changed,channelpath.gates(mix))
        a=paper.tensors(x)[0]
        torch.testing.assert_close(mix(a),fixed(a),rtol=1e-5,atol=2e-6)
        self.assertEqual(fixed(a).shape,(4,5,27,59))

    def test_temporary_group_rollback(self):
        import torch
        from workshop_lab.vision import gapfit,gapfront,recompose,edittrace
        model=gapfit.Gap(width=5).train()
        ref=copy.deepcopy(model)
        changed=copy.deepcopy(model)
        with torch.no_grad():
            changed.head.weight.add_(.25)
            changed.head.bias.add_(1)
        groups,density=recompose.changes("gap",ref,changed)
        self.assertEqual(list(groups),["head"])
        self.assertEqual(density["head.weight"]["moved"],5)
        low,high=ref.state_dict(),changed.state_dict()
        weights=model.head.weight.detach().clone()
        with self.assertRaises(RuntimeError):
            with gapfront.trial(model,groups,[.5],low,high):
                torch.testing.assert_close(model.head.weight,weights+.125)
                raise RuntimeError("early stop")
        self.assertTrue(torch.equal(model.head.weight,weights))
        with self.assertRaises(ValueError):
            gapfront.apply(model,dict(head=["head.weight","unknown"]),[1],low,high)
        self.assertTrue(torch.equal(model.head.weight,weights))
        recompose.apply(model,groups,1,0,low,high)
        self.assertTrue(torch.equal(model.head.weight,changed.head.weight))
        codes,labels=gapcodec.vector("저녁시간")
        x=np.asarray([codes],dtype=np.int64)
        y=np.asarray([labels])
        output=gapfit.infer(model,x,"cpu")
        self.assertTrue(model.training)
        self.assertEqual(gapfit.metric(output,y)["fp"],int(edittrace.gaploss(output,y,"extra")[0]))
