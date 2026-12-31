"""Run live-to-portable edits against a small, irregular, non-language network."""
import importlib.util as util
import tempfile
from pathlib import Path
import unittest
import numpy as np

enabled=all(util.find_spec(x) for x in ("torch","safetensors"))
if enabled:
    import torch
    from torch import nn
    from wsp_tools.wsp_live_surgery import LiveChain
    from wsp_tools.wsp_weight_lab import WeightVersionTree,ModuleDelta
    from wsp_tools.wsp_surgery import WeightPatchTransaction
    from workshop_core.adapters import stage_lora

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            for name in ("query","key","value","out_proj"):
                setattr(self,name,nn.Linear(8,8,bias=False))
        def forward(self,x):
            return x+self.out_proj(self.value(x)*torch.sigmoid(self.query(x)+self.key(x)))

    class Network(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks=nn.ModuleList([Block(),Block()])
            self.head=nn.Linear(8,3)
        def forward(self,x):
            for layer in self.blocks:x=layer(x)
            return self.head(x)


@unittest.skipUnless(enabled,"requires torch and safetensors")
class LivePort(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(45)
        self.model=m=Network()
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder=f=Path(self.tmp.name)
        self.base=f/"model.npz"
        self.weights={k:t.detach().clone()for k,t in m.state_dict().items()}
        np.savez(self.base,**{k:t.numpy()for k,t in self.weights.items()})
        self.p=LiveChain.project(self.base,f/"timeline")
        self.name="blocks.0.out_proj"
        self.name2="blocks.1.out_proj"
        self.b=torch.randn(8,1)*0.02
        self.a=torch.randn(1,8)
        self.x=torch.randn(2,7,8)

    def test_transaction_to_checkpoint_after_rollback(self):
        t=WeightPatchTransaction(self.model)
        layer=self.model.blocks[0].out_proj
        t.add_rank_k_patch(self.name,layer,self.b,self.a)
        with self.assertRaises(ValueError):t.stage_applied(self.p)
        t.apply()
        frozen=self.model(self.x).detach()
        rev=t.stage_applied(self.p)
        with torch.no_grad():layer.weight[2,4]+=0.2
        with self.assertRaisesRegex(ValueError,"Unrecorded"):t.stage_applied(self.p)
        t.rollback()
        self.assertTrue(torch.equal(layer.weight,self.weights[self.name+".weight"]))
        new=LiveChain.project(self.base,self.folder/"timeline")
        target=self.folder/"final"
        record=LiveChain.finalize(new,rev,target,weights_only=True)
        self.assertEqual(record["status"],"storage-only")
        with np.load(target/"model"/"model.npz") as arrays:
            reloaded=Network()
            reloaded.load_state_dict({k:torch.from_numpy(v)for k,v in arrays.items()})
        self.assertTrue(torch.equal(frozen,reloaded(self.x)))

    def test_rounding_and_different_base(self):
        m=self.model.to(torch.bfloat16)
        layer=m.blocks[0].out_proj
        np.savez(self.folder/"bf.npz",w=layer.weight.detach().float().numpy())
        p=LiveChain.project(self.folder/"bf.npz",self.folder/"bf")
        t=WeightPatchTransaction(m)
        t.add_rank_k_patch(self.name,layer,self.b,self.a)
        t.apply()
        with self.assertRaisesRegex(ValueError,"parent differs"):t.stage_applied(self.p)
        r=t.stage_applied(p,tensor_map={self.name:"w"})
        np.testing.assert_array_equal(p.read("w",r),layer.weight.detach().float().numpy())

    def test_all_branches_without_changing_live_head(self):
        m=self.model
        tree=WeightVersionTree(m)
        first=tree.commit_deltas("start",[ModuleDelta(self.name,self.b,self.a)])
        side=tree.commit_deltas("fork",[ModuleDelta(self.name2,self.b,self.a)])
        second=m.blocks[1].out_proj.weight.detach().clone()
        tree.rollback()
        last=tree.commit_deltas("main",[ModuleDelta(self.name2,-self.b,self.a)])
        snapshot=m(self.x).detach()
        revisions=tree.stage_branch(self.p,all_branches=True)
        self.assertEqual(tree.head_id,last.commit_id)
        self.assertEqual(len(revisions),4)
        np.testing.assert_array_equal(second.numpy(),self.p.read(self.name2+".weight",revisions[side.commit_id]))
        self.assertTrue(torch.equal(m(self.x),snapshot))
        ids=tree.stage_branch(self.p)
        self.assertNotIn(side.commit_id,ids)
        self.assertEqual(revisions[first.commit_id],ids[first.commit_id])
        self.assertEqual(revisions[last.commit_id],ids[last.commit_id])
        self.assertEqual(self.p.ledger.read(ids[last.commit_id])["parent"],ids[first.commit_id])

    def test_trace_nontext_and_export(self):
        from wsp_tools.backbones import discover
        from wsp_tools.wsp_wire_tracer import trace_and_build_wire_plan
        from wsp_tools.wsp_attention_surgeon import audit_attention_projections
        from wsp_tools.wsp_tool_lora_train import attach_spectral_lora,save_spectral_lora
        from wsp_tools.wsp_signal_tracer import SignalConnectionTracer
        from wsp_tools.wsp_weight_classifier import WeightTypeClassifier
        m=self.model
        blocks,key,head=discover(m)
        self.assertEqual(key,"blocks")
        self.assertEqual(len(audit_attention_projections(m,min_headroom_pct=0)[0]),8)
        self.assertEqual(WeightTypeClassifier().classify_pytorch_model(m)["total_weights"],9)
        links=SignalConnectionTracer(2,links=[(1,0)]).trace_pytorch_model(m)
        self.assertEqual(links["layers"][1]["reader_layers"],[0])
        m.blocks[0].eval()
        plan=trace_and_build_wire_plan(m,None,blocks,head,[self.name],rank=2,
                         anchor_inputs=[self.x[:,0]],trial_inputs=[self.x],hidden_width=8)
        self.assertEqual(plan["highways"]["L0"]["num_readers"],3)
        self.assertTrue(m.training)
        self.assertFalse(m.blocks[0].training)
        self.assertFalse(m.blocks[0].out_proj._forward_hooks)
        names,_,l=attach_spectral_lora(m,names=[self.name],rank=2,alpha=7,wire_plan=plan)
        self.assertEqual(names,[self.name])
        self.assertLess(l[0].anchor_leakage(),1e-5)
        with torch.no_grad():l[0].lora_B.normal_(0,0.03)
        path=str(self.folder/"factor.safetensors")
        save_spectral_lora(m,path)
        with self.assertRaises(FileExistsError):save_spectral_lora(m,path)
        r=stage_lora(self.p,path)["revision"]
        name=self.name+".weight"
        dense=self.weights[name]+l[0].scale*(l[0].lora_B@l[0].lora_A)
        np.testing.assert_allclose(self.p.read(name,r),dense.detach().numpy(),atol=2e-7)

    def test_bad_plan_and_empty_anchors(self):
        from wsp_tools.wsp_tool_lora_train import attach_spectral_lora,train_spectral_tool_lora
        m=self.model
        names=[self.name,self.name2]
        with self.assertRaisesRegex(ValueError,"anchor"):
            attach_spectral_lora(m,names=names,rank=2,wire_plan={"modules":{
              self.name2:dict(V_anchor=torch.zeros(2,3))}})
        self.assertTrue(all(p.requires_grad for p in m.parameters()))
        class Dummy:
            eos_token_id=None
        with self.assertRaisesRegex(ValueError,"training examples"):
            train_spectral_tool_lora(m,Dummy(),names=names,rank=2,examples=[],use_wire_tracer=False)
        self.assertTrue(all(p.requires_grad for p in m.parameters()))
        self.assertEqual(list(m.state_dict()),list(self.weights))
        out=attach_spectral_lora(m,names=names,rank=2,wire_plan={"modules":{
              self.name:dict(V_anchor=torch.empty(0,8))}})
        self.assertEqual(out[-1][0].anchor_leakage(),0)

    def test_protection_after_gain_and_rounding(self):
        from wsp_tools.wsp_signal_tracer import SignalConnectionTracer
        fn=SignalConnectionTracer.project_damage_free_delta
        a=torch.eye(4)
        output,stats=fn(a, V_anchor=a[[2,2]],U_protected_ports=a[:,[0,0]],
                        U_strong=(a[:,0:1]+a[:,1:2]),wire_boost=1.5,max_fro_norm=.5)
        self.assertLessEqual(output.norm(),.5)
        self.assertLess(float(output[0].norm()),1e-7)
        self.assertLess(float(output[:,2].norm()),1e-7)
        self.assertGreater(output[1,1],output[3,3])
        self.assertLess(stats["port_leak_after"],1e-7)
        with self.assertRaises(ValueError):fn(a,V_anchor=a[:,:2])
        self.assertEqual(fn(a,max_fro_norm=0)[0].abs().sum(),0)

    def test_spectral_and_recursive_ridge(self):
        from wsp_tools.wsp_spectral import export_diff_to_lora
        from wsp_tools.wsp_fwsp import RecursiveRidgePatcher
        name=self.name+".weight"
        new=self.weights[name]+self.b@self.a
        path=str(self.folder/"svd.safetensors")
        export_diff_to_lora({name:self.weights[name]}, {name:new},path,rank=1)
        revision=stage_lora(self.p,path)["revision"]
        np.testing.assert_allclose(self.p.read(name,revision),new.numpy(),atol=1e-4)
        patch=RecursiveRidgePatcher(8,3)
        patch.observe(torch.eye(8),torch.randn(8,3))
        storage=str(self.folder/"state.safetensors")
        patch.save_state(storage)
        resume=RecursiveRidgePatcher.load_state(storage)
        self.assertTrue(torch.equal(patch.G,resume.G))
        self.assertTrue(torch.equal(patch.M,resume.M))
        self.assertEqual(resume.solve_patch(max_rank=2)[2]["rank"],2)
