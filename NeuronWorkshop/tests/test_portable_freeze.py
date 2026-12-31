"""Causal state training and physical graph export, independently run in ONNX Runtime."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

from workshop_core.common import WorkshopError
from workshop_core.freeze import freeze,freeze_pair
from workshop_core.archive import ArchiveProject,undo_archive
from workshop_core.runners import OnnxRuntime
from workshop_core.evaluation import evaluate,replay_check

def has(*items):return all(importlib.util.find_spec(v)for v in items)
if has("torch"):
    import torch
    from torch import nn
    from wsp_tools.wsp_whitematter_train import WhiteMatterKVSourceMixer,train_hf_whitematter

    class Network(nn.Module):
        def __init__(self,mixer):
            super().__init__()
            self.router=mixer

        def forward(self,state,source,mask):
            return self.router.strict_causal_top_down(state,source,1,attention_mask=mask)


@unittest.skipUnless(has("torch"),"torch extra")
class Attention(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9)
        self.m=WhiteMatterKVSourceMixer(2,5,top_down_rank=3,attention_size=7)
        self.x=torch.randn(3,7,5)
        self.source=torch.randn(3,7,3,5)
        self.mask=torch.tensor([[1,1,1,1,1,1,1],[0,0,1,1,1,1,0],[0,0,0,0,0,0,0]])

    def test_causal_padding_gradients(self):
        with torch.no_grad():self.m.o_proj.weight.normal_()
        original=Network(self.m)(self.x,self.source,self.mask)
        self.assertTrue(torch.equal(original[:,0],self.x[:,0]))
        self.assertTrue(torch.equal(original[1,:3],self.x[1,:3]))
        self.assertTrue(torch.equal(original[2],self.x[2]))
        self.source[:,4:]+=120
        self.source[1,:2]-=220
        changed=Network(self.m)(self.x,self.source,self.mask)
        torch.testing.assert_close(original[:,:5],changed[:,:5])
        self.assertFalse(torch.equal(original[0,5:],changed[0,5:]))
        changed.sum().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all()for p in self.m.parameters()))

    def test_fit_routed_copy_and_exclude_inputs(self):
        def data(n):
            x=torch.randn(n,4,5)
            src=torch.randn(n,4,3,5)
            y=x.clone()
            y[:,1:]+=src[:,0:1,1,:]*.05
            return dict(query=x,source=src,target=y)
        train,check=data(32),data(8)
        with self.assertRaisesRegex(WorkshopError,"overlap"):
            train_hf_whitematter(self.m,[train],[train],layer=0)
        fitted,stats=train_hf_whitematter(self.m,[train],[check],layer=1,steps=20,max_ratio=.5)
        self.assertLess(stats["selected"],stats["initial"])
        self.assertTrue(stats["trace"][stats["step"]-1]["within_limit"])
        self.assertFalse(self.m.o_proj.weight.count_nonzero())
        self.assertTrue(fitted.o_proj.weight.count_nonzero())
        self.assertFalse(stats["graded"])

    @unittest.skipUnless(has("onnx","onnxruntime","onnxscript"),"ONNX export extras")
    def test_attention_in_standalone_network(self):
        with torch.no_grad():self.m.o_proj.weight.normal_()
        rows=[dict(state=self.x,source=self.source,mask=self.mask),
              dict(state=self.x[:1,:4],source=self.source[:1,:4],mask=self.mask[:1,:4]),
              dict(state=self.x[:2,:1],source=self.source[:2,:1],mask=self.mask[:2,:1])]
        with tempfile.TemporaryDirectory()as d:
            out=Path(d)/"model"
            report=freeze(Network(self.m),out,rows,inputs=list(rows[0]),outputs=["result"],
                 dynamic={k:{0:"batch",1:"tokens"} for k in rows[0]})
            self.assertGreater(report["operators"],3)
            self.assertLess(report["worst"],1e-4)
            self.assertFalse(report["graded"])
            self.assertEqual({p.name for p in out.iterdir()},{"network.onnx","parity.json"})

    @unittest.skipUnless(has("onnx","onnxruntime","onnxscript"),"ONNX export extras")
    def test_joint_topology_freeze_and_undo(self):
        first=nn.Linear(2,2,bias=False)
        new=nn.Sequential(nn.Linear(2,3,bias=False),nn.ReLU(),nn.Linear(3,2,bias=False))
        with torch.no_grad():
            first.weight.copy_(torch.tensor([[1.,0],[0,.5]]))
            new[0].weight.copy_(torch.tensor([[1.,0],[0.,.5],[0.,1.]]))
            new[2].weight.copy_(torch.tensor([[1.,0,0],[0.,1.,1.]]))
        examples=[dict(source=torch.randn(k,2))for k in (5,1,2)]
        with tempfile.TemporaryDirectory()as d:
            root=Path(d)/"live"
            revision=freeze_pair(first,new,root,examples,inputs=["source"],outputs=["scores"],
                                 dynamic={"source":{0:"batch"}})["revision"]
            self.assertTrue(first.training and new.training)
            base=root/"original"/"network.onnx"
            before=base.read_bytes()
            j=ArchiveProject(base,root/"history",create=False)
            rows=([1.,1.],[1.,0.],[0.,1.],[2.,1.])
            cases=dict(cases=[dict(id=str(i),input=x,accept=[int(1.5*x[1]>x[0])])for i,x in enumerate(rows)],
                       batches=[1,2])
            run=OnnxRuntime()
            e=evaluate(j,revision,cases,run)
            self.assertTrue(e["summary"]["eligible"])
            j.bake(revision,root/"release",evidence=e,replay=replay_check(e,run))
            base.unlink()
            undo_archive(root/"release",root/"history",root/"rollback")
            self.assertEqual(next((root/"rollback").rglob("network.onnx")).read_bytes(),before)

    @unittest.skipUnless(has("onnx","onnxruntime","onnxscript"),"ONNX export extras")
    def test_refuse_false_dynamic_axis(self):
        with tempfile.TemporaryDirectory()as d:
            out=Path(d)/"bad"
            with self.assertRaisesRegex(ValueError,"two sizes"):
                freeze(nn.Linear(2,2),out,[dict(x=torch.randn(2,2))for _ in range(2)],
                       inputs=["x"],outputs=["y"],dynamic={"x":{0:"batch"}})
            self.assertFalse(out.exists())
