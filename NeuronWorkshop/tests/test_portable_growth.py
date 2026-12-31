from pathlib import Path
import tempfile
import unittest
import importlib.util
import copy
import json
import numpy as np

from workshop_core import open_model,ArchiveProject
from workshop_core.resize import stage_growth,stage_resize
from workshop_core.archive import undo_archive,Artifact
from workshop_core.common import WorkshopError

native=all(importlib.util.find_spec(s)for s in ("torch","safetensors","transformers"))


@unittest.skipUnless(importlib.util.find_spec("safetensors"),"Optional format validation")
class Growth(unittest.TestCase):
    def setUp(self):
        f=tempfile.TemporaryDirectory()
        self.addCleanup(f.cleanup)
        self.d=Path(f.name)

    def test_rebuild_and_chain_one_file(self):
        from safetensors.numpy import save_file,load_file
        from safetensors import safe_open
        tensors=dict(untouched=np.array([13],np.int32),up=np.ones((3,8),np.float32),
                     down=np.ones((4,3),np.float16),bias=np.ones(3,np.float32))
        m=self.d/"test.safetensors"
        save_file(tensors,str(m),metadata={"study":"widen"})
        j=ArchiveProject(m,self.d/"archive")
        first=stage_resize(j,{
            "bias":np.zeros(3),"up":tensors["up"]*-1.})
        spec=dict(up="up",down="down",bias="bias",activation="relu")
        second=stage_growth(j,m,dict(pairs=[dict(host=spec,donor=spec,sources=[1,2])]),parent=first["revision"])
        self.assertEqual(second["widths"],[[3,5]])
        j.bake(second["revision"],self.d/"finish",weights_only=True)
        path=self.d/"finish/model/test.safetensors"
        data=load_file(str(path))
        np.testing.assert_array_equal(data["bias"],[0,0,0,1,1])
        np.testing.assert_array_equal(data["up"][:,0],[-1,-1,-1,1,1])
        self.assertEqual(data["down"].shape,(4,5))
        self.assertEqual(data["down"].dtype,np.dtype("float16"))
        np.testing.assert_array_equal(data["untouched"],tensors["untouched"])
        with safe_open(path,framework="numpy")as f:
            self.assertEqual(f.metadata(),{"study":"widen"})
        with self.assertRaises(WorkshopError):
            stage_resize(j,dict(untouched=np.array([1,2],np.int32)))
        with self.assertRaises(WorkshopError):
            stage_resize(j,dict(bias=np.zeros((4,3))))
        with self.assertRaises(WorkshopError):
            stage_resize(j,[("bias",np.ones(3)),("bias",np.ones(3))])

    @unittest.skipUnless(native,"Native inference")
    def test_sharded_bert_and_native_undo(self):
        import torch
        from transformers import BertConfig,BertForSequenceClassification
        torch.manual_seed(904)
        config=BertConfig(vocab_size=29,hidden_size=16,num_attention_heads=4,
                       intermediate_size=32,num_hidden_layers=2,num_labels=3)
        original=BertForSequenceClassification(config).eval()
        donor=BertForSequenceClassification(config).eval()
        reference=copy.deepcopy(original)
        path=self.d/"base"
        original.save_pretrained(path,safe_serialization=True,max_shard_size="7KB")
        donor.save_pretrained(self.d/"donor",safe_serialization=True)
        state=Artifact(path).snapshot()
        j=ArchiveProject(path,self.d/"history")
        steps=[]
        for i,block in enumerate(reference.bert.encoder.layer):
            other=donor.bert.encoder.layer[i]
            key=f"bert.encoder.layer.{i}."
            pair=dict(up=key+"intermediate.dense.weight",bias=key+"intermediate.dense.bias",
                      down=key+"output.dense.weight",activation="gelu")
            channels=[i,11,9]
            steps.append(dict(host=pair,donor=pair,sources=channels,gain=.72))
            def cat(x,y,dim=0):
                return torch.nn.Parameter(torch.cat((x,y),dim=dim))
            left,right=block.intermediate.dense,other.intermediate.dense
            left.weight=cat(left.weight,right.weight[channels])
            left.bias=cat(left.bias,right.bias[channels])
            left.out_features+=3
            left,right=block.output.dense,other.output.dense
            left.weight=cat(left.weight,.72*right.weight[:,channels],1)
            left.in_features+=3
        opts=dict(width_field="intermediate_size",count_field="num_hidden_layers")
        with self.assertRaisesRegex(WorkshopError,"every affected"):
            stage_growth(j,self.d/"donor",dict(pairs=steps[:1],**opts))
        self.assertEqual(j.ledger.list(),[])
        info=stage_growth(j,self.d/"donor",dict(pairs=steps,**opts))
        self.assertEqual(info["dimensions"],{"intermediate_size":[32,35]})
        j.bake(info["revision"],self.d/"export",weights_only=True)
        model=self.d/"export/model"
        self.assertEqual(open_model(model).info["indexed"],True)
        fresh=BertForSequenceClassification.from_pretrained(model,local_files_only=True).eval()
        self.assertEqual(fresh.config.intermediate_size,35)
        ids=torch.randint(1,28,(7,18))
        with torch.no_grad():
            out=fresh(ids).logits
            self.assertFalse(torch.equal(original(ids).logits,out))
            torch.testing.assert_close(reference(ids).logits,out,atol=3.e-8,rtol=1.e-6)
        path.rename(self.d/"disconnected")
        (self.d/"donor").rename(self.d/"disconnected-donor")
        undo_archive(self.d/"export",self.d/"history",self.d/"back")
        self.assertEqual(state,Artifact(self.d/"back/model").snapshot())

    @unittest.skipUnless(native,"Native inference")
    def test_gated_native_model(self):
        import torch
        from transformers import LlamaConfig,LlamaForCausalLM
        torch.manual_seed(79)
        cfg=LlamaConfig(vocab_size=31,hidden_size=24,num_attention_heads=4,num_key_value_heads=2,
                        num_hidden_layers=2,intermediate_size=40,hidden_act="silu")
        net=LlamaForCausalLM(cfg).eval()
        other=LlamaForCausalLM(cfg).eval()
        net.save_pretrained(self.d/"host",safe_serialization=True)
        other.save_pretrained(self.d/"donor",safe_serialization=True)
        j=ArchiveProject(self.d/"host",self.d/"archive")
        pairs=[]
        for i in range(2):
            base=f"model.layers.{i}.mlp."
            spec={k:base+k+"_proj.weight"for k in ("gate","up","down")}
            spec["activation"]="silu"
            pairs.append(dict(host=spec,donor=spec,sources=[0,7,9,11],gain=.5))
        info=stage_growth(j,self.d/"donor",dict(pairs=pairs,width_field="intermediate_size",block_count=2))
        j.bake(info["revision"],self.d/"wider",weights_only=True)
        grown=LlamaForCausalLM.from_pretrained(self.d/"wider/model",local_files_only=True).eval()
        x=torch.randn(2,7,24)
        with torch.no_grad():
            for a,b,c in zip(net.model.layers,other.model.layers,grown.model.layers):
                self.assertEqual(c.mlp.up_proj.weight.shape,(44,24))
                hidden=b.mlp.act_fn(b.mlp.gate_proj(x))*b.mlp.up_proj(x)
                sel=[0,7,9,11]
                want=a.mlp(x)+.5*hidden[:,:,sel]@b.mlp.down_proj.weight[:,sel].T
                torch.testing.assert_close(c.mlp(x),want,rtol=1.e-5,atol=1.e-8)
            data=torch.tensor([[2,3,7,9]])
            self.assertTrue(grown(data).logits.isfinite().all())
            self.assertFalse(torch.equal(grown(data).logits,net(data).logits))
