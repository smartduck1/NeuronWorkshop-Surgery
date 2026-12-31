"""Independent random architectures with real tokenizers, alignment and cleanup checks."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np

from workshop_core import Project
from workshop_core.runners import runner_from_config
from wsp_tools import wsp_readout,wsp_route_demo,wsp_behavior,wsp_score

class Basic(unittest.TestCase):
    def test_only_selected_rows_changed(self):
        with tempfile.TemporaryDirectory()as d:
            w=Path(d)
            a=np.arange(56,dtype="f4").reshape(8,7)
            np.savez(w/"x.npz",table=a)
            j=Project(w/"x.npz",w/"history")
            rev=wsp_route_demo.stage_rows(j,"table",[5,1],np.eye(3,7),np.array([[1,2,3],[4,5,6]]))
            actual=j.model.slot("table").decode(j.overlay(rev).resolve("table"))
            expected=a.copy()
            expected[[5,1],:3]+=np.arange(1,7).reshape(2,3)
            np.testing.assert_array_equal(actual,expected)
            with self.assertRaises(ValueError):
                wsp_route_demo.stage_rows(j,"table",[3,3],np.eye(3,7),np.ones((2,3)))

    def test_alternate_names(self):
        rows=wsp_behavior.control_set([("x","a")],[["red","yellow"]],labels=["fire","daylight"])
        self.assertEqual(len(rows),3)
        scores=wsp_behavior.score(["a","fire","daylight."],["x","fire","daylight"],rows)
        self.assertEqual(scores["improvements"],1)
        self.assertEqual(scores["regressions"],0)
        self.assertEqual(scores["equivalent_changes"],1)
        with tempfile.TemporaryDirectory()as d:
            p=Path(d)/"pairs.jsonl"
            p.write_text('{"id":"first","before":"one","after":"1","accept":["one","1"]}\n')
            self.assertEqual(wsp_score.from_jsonl(p)["groups"]["all"]["changed_correct"],1)


@unittest.skipUnless(all(importlib.util.find_spec(k)for k in ("transformers","torch","tokenizers")),"text generation extras")
class Encoders(unittest.TestCase):
    def setUp(self):
        import torch
        import transformers as tr
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        self.torch=torch
        torch.manual_seed(127)
        vocab=["[PAD]","[UNK]","[EOS]","can","run","a","test","won","sing","first","they"]
        t=Tokenizer(WordLevel(dict(zip(vocab,range(len(vocab)))),unk_token=vocab[1]))
        t.pre_tokenizer=Whitespace()
        self.tok=tr.PreTrainedTokenizerFast(tokenizer_object=t,unk_token=vocab[1],
               eos_token=vocab[2],pad_token=vocab[0])
        cfg=dict(vocab_size=len(vocab),pad_token_id=0,eos_token_id=2,bos_token_id=2)
        self.pair=tr.T5ForConditionalGeneration(tr.T5Config(**cfg,d_model=24,d_kv=8,d_ff=29,num_layers=2,
               num_decoder_layers=1,num_heads=3,decoder_start_token_id=0)).eval()
        self.causal=tr.GPT2LMHeadModel(tr.GPT2Config(**cfg,n_embd=18,n_layer=2,n_head=3,n_positions=32)).eval()
        self.texts=["they can run","sing","a test","they run a test"]

    def test_both_styles(self):
        torch=self.torch
        for model in (self.pair,self.causal):
            tags=[0,1,-1]
            full=wsp_readout.extract(model,self.tok,self.texts,tags)
            one=wsp_readout.extract(model,self.tok,self.texts,tags,batch_size=1)
            for k in tags:
                torch.testing.assert_close(full[k],one[k],atol=2e-5,rtol=2e-5)
                self.assertEqual(len(full[k]),4)
            fit=wsp_readout.fit_head(full[1],torch.tensor([0,1,0,1]),2,.01)
            self.assertEqual(tuple(wsp_readout.predict(fit,full[1]).shape),(4,2))
            x,y=wsp_route_demo.read_head(model,self.tok,self.texts,batch_size=3)
            guided,z=wsp_behavior.features(model,self.tok,self.texts,[2,4,1,3],batch_size=3)
            torch.testing.assert_close(guided[::2],x)
            torch.testing.assert_close(z[::2],y)
            self.assertEqual(len(guided),8)
            samples=wsp_behavior.generate(model,self.tok,self.texts,records=True,max_tokens=3)
            self.assertEqual([row["tokens"][0] for row in samples],y.argmax(1).tolist())
            self.assertFalse(model.get_output_embeddings()._forward_pre_hooks)

    def test_restore_inference_and_failed_hooks(self):
        self.causal.train()
        self.causal.transformer.h[0].eval()
        self.tok.pad_token=None
        self.tok.padding_side="right"
        previous=[m.training for m in self.causal.modules()]
        with self.assertRaises((ValueError,IndexError,RuntimeError)):
            wsp_behavior.features(self.causal,self.tok,self.texts,[32]*4)
        self.assertEqual(previous,[m.training for m in self.causal.modules()])
        self.assertIsNone(self.tok.pad_token)
        self.assertEqual(self.tok.padding_side,"right")
        self.assertFalse(self.causal.get_output_embeddings()._forward_pre_hooks)

    def test_real_seq2seq_reload(self):
        with tempfile.TemporaryDirectory()as d:
            self.tok.save_pretrained(d)
            self.pair.save_pretrained(d,safe_serialization=True)
            req=dict(batch_size=4,items=[dict(id=str(k),input=s)for k,s in enumerate(self.texts)])
            runner=runner_from_config(dict(type="transformers",layers=["encoder.1","decoder.-1"],
                                            max_tokens=4,device="cpu"))
            group=runner(Path(d),req)["rows"]
            solo=runner(Path(d),dict(req,batch_size=1))["rows"]
            for a,b in zip(group,solo):
                self.assertEqual(a["tokens"],b["tokens"])
                self.assertEqual(a["prompt_ids"],b["prompt_ids"])
                self.assertEqual(len(a["trace"]),2)
                for t,u in zip(a["trace"],b["trace"]):
                    np.testing.assert_allclose(t["values"],u["values"],atol=1.e-5,rtol=1.e-5)
