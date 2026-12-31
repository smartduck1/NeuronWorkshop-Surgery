"""Measure real decoder error, neighboring changes and bit-exact restoration."""
from pathlib import Path
import hashlib,importlib.util,unittest,tempfile

import numpy as np

from workshop_core import Project
from workshop_core.history import undo
from workshop_core.kquant import KQUANTS,fit
from workshop_core.model import QUANT

@unittest.skipUnless(importlib.util.find_spec("gguf"),"GGUF extra")
class PackedWeights(unittest.TestCase):
    def test_gguf_quantized_bake_and_reverse(self):
        import gguf
        x=np.random.default_rng(9117).normal(size=(4,256)).astype("f4")
        with tempfile.TemporaryDirectory()as tmp:
            root=Path(tmp)
            model=root/"packed.gguf"
            writer=gguf.GGUFWriter(model,"llama")
            for kind in QUANT:
                qt=gguf.GGMLQuantizationType[kind]
                if kind in KQUANTS:
                    width=gguf.GGML_QUANT_SIZES[qt][1]
                    b=fit(kind,x,np.zeros((4,width),"u1"))
                    err=np.std(gguf.dequantize(b,qt)-x)/np.std(x)
                    self.assertLess(err,dict(Q2_K=.38,Q3_K=.22,Q4_K=.105,Q5_K=.061,Q6_K=.031)[kind])
                else:
                    b=gguf.quantize(x,qt)
                writer.add_tensor(kind,b,raw_dtype=qt)
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
            writer.close()
            j=Project(model,root/"revisions")
            ops=[]
            for name in QUANT:
                # Choose a representable target on the same quantization grid.
                q=j.read(name)
                self.assertEqual(q.shape,x.shape)
                pick=int(np.argmax(np.abs(q[0,:16]-q[0,0])))
                ops.append(dict(target=name,op="set",slice=[0,0],value=float(q[0,pick])))
            r=j.stage(dict(edits=ops,limits=dict(collateral=0,erased=0)))
            rows=j.ledger.read(r)["changes"]
            self.assertEqual(len(rows),10)
            self.assertTrue(all(x["metrics"]["changed"]==1 for x in rows))
            j.bake(r,root/"baked",weights_only=True)
            info=undo(root/"baked",j.root,root/"original")
            self.assertTrue(info["exact_files"])
            self.assertEqual((root/"original/model/packed.gguf").read_bytes(),model.read_bytes())

    def test_zero_and_boundary_blocks(self):
        import gguf
        for kind in KQUANTS:
            qt=gguf.GGMLQuantizationType[kind]
            width=gguf.GGML_QUANT_SIZES[qt][1]
            x=np.zeros((2049,256),"f4")
            x[[0,2047,2048],:]=np.array([1,-1,0.5])[:,None]
            old=np.zeros((len(x),width),"u1")
            b=fit(kind,x,old)
            np.testing.assert_allclose(gguf.dequantize(b,qt),x,atol=0.01)
            np.testing.assert_array_equal(b[1:2047],old[1:2047])
