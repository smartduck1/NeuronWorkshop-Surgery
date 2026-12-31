"""Compare baked outputs with the actual reference implementations, using new local test networks."""
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from workshop_core import Project
from workshop_core.history import undo,verify_bake
from workshop_core.adapters import stage_lora,from_state,low_rank_difference
from workshop_core.common import WorkshopError

def has(*names):
    return all(importlib.util.find_spec(name) is not None for name in names)


class OtherArchitectures(unittest.TestCase):
    def setUp(self):
        f=tempfile.TemporaryDirectory()
        self.addCleanup(f.cleanup)
        self.home=Path(f.name)
        self.base=self.home/"base.npz"
        np.savez(self.base,**{"weight":np.arange(15,dtype=np.float32).reshape(5,3)})
        self.project=Project(self.base,self.home/"history")

    def test_dense_dropin(self):
        w=self.project.read("weight")
        delta=np.arange(5)[:,None]*np.array([0.1,0.05,1.0])
        r=from_state(self.project,dict(weight=w+delta))
        low=low_rank_difference(w,w+delta,1)
        self.assertLess(low["energy_lost"],1e-12)
        np.testing.assert_allclose(self.project.read("weight",r),w+delta,rtol=1e-6)

    def test_explicit_scale(self):
        p=self.home/"update.npz"
        np.savez(p,**{"fc.lora_A":np.ones((2,3)),"fc.lora_B":np.ones((5,2))})
        for kwargs in (dict(scale=0.5),dict(targets={"fc":"weight"})):
            with self.assertRaises(WorkshopError):
                stage_lora(self.project,p,**kwargs)
        r=stage_lora(self.project,p,targets={"fc":"weight"},scale=0.3)
        np.testing.assert_allclose(self.project.read("weight",r["revision"]),self.project.read("weight")+0.6)

    @unittest.skipUnless(has("safetensors"),"adapter file")
    def test_wsp_scale(self):
        from safetensors.numpy import save_file
        p=self.home/"update.safetensors"
        save_file({"fc.lora_A":np.ones((2,3)),"fc.lora_B":np.ones((5,2))},str(p),
                  metadata={"wsp_scales":json.dumps({"fc":0.1})})
        r=stage_lora(self.project,p,targets={"fc":"weight"})
        self.assertEqual(r["targets"][0]["scale"],0.1)

    @unittest.skipUnless(has("transformers","torch","peft"),"PEFT cross-runtime check")
    def test_bert_reference(self):
        import torch
        from transformers import BertConfig,BertForSequenceClassification
        from peft import LoraConfig,get_peft_model
        torch.manual_seed(395)
        config=BertConfig(vocab_size=42,hidden_size=24,num_attention_heads=3,intermediate_size=36,
                         max_position_embeddings=48,num_hidden_layers=2,num_labels=4)
        original=BertForSequenceClassification(config).eval()
        path=self.home/"BERT"
        original.save_pretrained(path,safe_serialization=True,max_shard_size="10KB")
        peft=get_peft_model(original,LoraConfig(r=3,lora_alpha=5,target_modules=["query","value"],
                                                use_rslora=True,init_lora_weights=False))
        peft.eval()
        data=torch.randint(1,41,(5,10))
        with torch.inference_mode():
            expected=peft(input_ids=data).logits
        adapter=self.home/"adapter"
        peft.save_pretrained(adapter,safe_serialization=True)
        project=Project(path,self.home/"studies")
        r=stage_lora(project,adapter)
        self.assertEqual(len(r["targets"]),4)
        ref=peft.merge_and_unload(safe_merge=True).eval()
        dest=self.home/"merged"
        project.bake(r["revision"],dest,weights_only=True)
        undo(dest,project.root,self.home/"restore")
        self.assertTrue(json.loads((self.home/"restore/receipt.json").read_text())["exact_files"])
        check=BertForSequenceClassification.from_pretrained(dest/"model",local_files_only=True).eval()
        with torch.inference_mode():
            out=check(input_ids=data).logits
        self.assertLess(float((out-expected).abs().max()),1e-6)
        for k,v in ref.state_dict().items():
            torch.testing.assert_close(v,check.state_dict()[k],rtol=0,atol=1e-7)
        self.assertFalse(any("lora" in name for name,_ in check.named_parameters()))

    @unittest.skipUnless(has("keras","torch","h5py"),"Keras package test")
    def test_keras(self):
        os.environ.setdefault("KERAS_BACKEND","torch")
        import keras
        net=keras.Sequential([keras.Input((3,)),keras.layers.Dense(5,use_bias=False)])
        net.set_weights([self.project.read("weight").T])
        file=self.home/"model.keras"
        net.save(file)
        j=Project(file,self.home/"k",trusted=True)
        key=next(iter(j.model.slots))
        rev=j.stage(dict(edits=[dict(op="add",target=key,slice=[0,1],value=0.75)]))
        dest=self.home/"new"
        j.bake(rev,dest,weights_only=True)
        fresh=keras.models.load_model(dest/"model/model.keras",safe_mode=True)
        x=np.eye(3,dtype=np.float32)
        output=keras.ops.convert_to_numpy(fresh(x))
        delta=output-keras.ops.convert_to_numpy(net(x))
        self.assertAlmostEqual(float(delta[0,1]),0.75)
        self.assertEqual(int(np.count_nonzero(delta)),1)

    @unittest.skipUnless(has("transformers","torch","tokenizers"),"HF generation test")
    def test_hf_language_runner(self):
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import GPT2Config,GPT2LMHeadModel,PreTrainedTokenizerFast
        from workshop_core.runners import Transformer
        import torch
        torch.manual_seed(30)
        vocab=["[PAD]","[UNK]","[EOS]","how","is","it","today","sunny","cold","warm"]
        tokenizer=Tokenizer(WordLevel({w:i for i,w in enumerate(vocab)},unk_token="[UNK]"))
        tokenizer.pre_tokenizer=Whitespace()
        tok=PreTrainedTokenizerFast(tokenizer_object=tokenizer,unk_token=vocab[1],
                                  eos_token=vocab[2],pad_token=vocab[0])
        net=GPT2LMHeadModel(GPT2Config(n_embd=16,n_layer=1,n_head=2,vocab_size=len(vocab),
                            n_positions=32,pad_token_id=0,bos_token_id=2,eos_token_id=2)).eval()
        path=self.home/"tiny-gpt"
        tok.save_pretrained(path)
        net.save_pretrained(path,safe_serialization=True)
        j=Project(path,self.home/"generation")
        rev=j.stage(dict(edits=[dict(op="add",target="transformer.h.0.attn.c_attn.weight",
                                      slice=[0,1],value=0.35)]))
        dest=self.home/"new-gpt"
        j.bake(rev,dest,weights_only=True)
        obs=Transformer(max_tokens=3)
        req=dict(batch_size=2,items=[dict(id="a",input="how is it"),dict(id="b",input="today")])
        results=obs(dest/"model",req)["rows"]
        single=obs(dest/"model",dict(req,batch_size=1))["rows"]
        self.assertEqual([r["tokens"]for r in results],[r["tokens"]for r in single])
        self.assertTrue(all(0<len(r["tokens"])<=3 and r["stop"]in ("length","stop")for r in results))
