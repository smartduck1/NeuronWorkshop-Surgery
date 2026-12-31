"""Warm generation must match cold controls, including on a real tiny local transformer."""
import tempfile
from pathlib import Path
import unittest
import importlib.util
import numpy as np
from workshop_core import Project
from workshop_core.common import WorkshopError
from workshop_core.prefix import prepare,resume,benchmark,probe


class KeyReuse(unittest.TestCase):
    def test_single_use_and_fallback(self):
        for stamp,encoded,n in [("base",[1,2,4],2),("base",[1,8,3,4],0),
                               ("edit",[1,2,3],0),("base",[1,2],0)]:
            t=prepare([1,2,3],"base",list)
            out,info=resume(t,encoded,stamp,lambda state,ids,k:list(state or [])+list(ids))
            self.assertEqual(out,encoded)
            self.assertEqual(info["reused"],n)
            self.assertIsNone(t.state)
            with self.assertRaisesRegex(WorkshopError,"new prefix"):
                resume(t,encoded,stamp,None)

    def test_reject_drift_and_empty_reuse(self):
        def generate(delta):
            def run(cache,ids,n):
                a=np.array([[0.,1.],[1.,2.]])
                if n:a[1,0]+=delta
                return a
            return run
        for change,expected in ((0.,True),(1e-4,False),(2.,False)):
            summary=benchmark([dict(id="x",draft=[1,2],final=[1,3])],list,list,generate(change),
                           identity="model",repeats=2)
            self.assertEqual(summary["verified"],expected)
            self.assertEqual(summary["matched"],change<1.)
            self.assertEqual(summary["measurements"][0]["first_difference"],1 if change>1 else None)
        missed=benchmark([dict(id="x",draft=[7,2],final=[1,3])],list,list,generate(0.),identity="model")
        self.assertFalse(missed["verified"])
        self.assertEqual(missed["reused"],0)

    @unittest.skipUnless(all(importlib.util.find_spec(k)for k in ("torch","transformers","tokenizers")),"optional decoder")
    def test_causal_decoder_token_merge(self):
        import torch
        import transformers as tr
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        torch.manual_seed(283)
        vocab=["[PAD]","[UNK]","[EOS]","they","like","work","workshop","today"]
        tok=Tokenizer(WordLevel({w:i for i,w in enumerate(vocab)},unk_token="[UNK]"))
        tok.pre_tokenizer=Whitespace()
        tokenizer=tr.PreTrainedTokenizerFast(tokenizer_object=tok,unk_token=vocab[1],
               eos_token=vocab[2],pad_token=vocab[0])
        model=tr.GPT2LMHeadModel(tr.GPT2Config(vocab_size=len(vocab),bos_token_id=2,
                   pad_token_id=0,eos_token_id=2,n_embd=16,n_layer=2,n_head=2,n_positions=64))
        with tempfile.TemporaryDirectory()as tmp:
            dest=Path(tmp)/"ckpt"
            model.save_pretrained(dest)
            tokenizer.save_pretrained(dest)
            p=Project(dest,Path(tmp)/"h")
            items=[dict(id="same head",draft="they like work",final="they like workshop today"),
                  dict(id="different",draft="they like work",final="workshop today")]
            report=probe(p,"base",items,max_tokens=4,repeats=3,warmup=0)
            self.assertTrue(report["verified"])
            self.assertEqual(report["reused"],3)
            self.assertEqual(report["calls"],6)
            self.assertEqual(report["measurements"][0]["reused"],2)
            self.assertNotIn("workshop today",str(report))
            control=probe(p,"base",items[:1],reserve=0,max_tokens=2,repeats=2,warmup=0)
            self.assertFalse(control["verified"])
            self.assertEqual(control["measurements"][0]["reason"],"prefix changed")
