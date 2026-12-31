"""Exercise the actual interchange libraries when installed. No external weights are needed."""
import importlib.util
from pathlib import Path
import json
import tempfile
import unittest

import numpy as np

from workshop_core.formats import open_model
from workshop_core.common import WorkshopError

def has(name):
    return importlib.util.find_spec(name) is not None


class ModelTest(unittest.TestCase):
    def setUp(self):
        td=tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.home=Path(td.name)
        self.w=np.linspace(-1.3,2.3,96,dtype="f4").reshape(3,32)
        self.data=dict(weight=self.w, idx=np.arange(8), scalar=np.float32(0.25))

    def roundtrip(self,path,targets):
        model=open_model(path,trusted=True)
        initial=model.snapshot()
        edits={}
        for name in targets:
            slot=model.slot(name)
            values=model.read(name).copy()
            values.flat[1]+=2.5
            raw=model.raw(name)
            edits[name]=slot.encode(values,raw)
            self.assertNotEqual(edits[name],raw)
        folder=self.home/("write-"+path.name)
        folder.mkdir()
        model.write(folder,edits)
        fresh=open_model(folder/model.entry,trusted=True)
        model.verify_copy(fresh,edits)
        self.assertEqual(model.snapshot(),initial)
        self.assertNotEqual(fresh.snapshot(),initial)
        return fresh

    def test_npz(self):
        f=self.home/"a.npz"
        np.savez_compressed(f,**self.data)
        self.roundtrip(f,["weight"])
        np.savez(f,objects=np.array([dict(example=3)],dtype=object))
        with self.assertRaises(WorkshopError):
            open_model(f)

    def test_raw(self):
        (self.home/"data.bin").write_bytes(b"metadata"+self.w.tobytes()+b"tail")
        p=self.home/"model.wsp.json"
        t=dict(shape=list(self.w.shape),dtype="F32",file="data.bin",offset=8)
        def dump(tensors):
            p.write_text(json.dumps(dict(format="workshop.binary.v1",tensors=tensors)))
        dump(dict(layer=t))
        self.roundtrip(p,["layer"])
        for obj in (dict(a=t,b=t),dict(a=t|dict(offset=75)),dict(a=t|dict(file="../data.bin"))):
            dump(obj)
            with self.assertRaises(WorkshopError):
                open_model(p)

    @unittest.skipUnless(has("safetensors"),"SafeTensors cross-check")
    def test_safetensors(self):
        from safetensors.numpy import save_file,load_file
        p=self.home/"x.safetensors"
        save_file({k:np.asarray(v)for k,v in self.data.items()},p,metadata={"other":"abc"})
        result=self.roundtrip(p,["weight"])
        np.testing.assert_array_equal(result.read("weight"),load_file(result.path)["weight"])

    @unittest.skipUnless(has("safetensors"),"SafeTensors cross-check")
    def test_shards(self):
        from safetensors.numpy import save_file
        p=self.home/"base"
        p.mkdir()
        for i in range(2):
            save_file({f"W{i}":self.w+i},p/f"{i}.safetensors")
        (p/"config.json").write_text('{"version":2}')
        index=p/"model.safetensors.index.json"
        index.write_text(json.dumps(dict(weight_map={"W0":"0.safetensors","W1":"1.safetensors"})))
        out=self.roundtrip(p,["W0"])
        self.assertEqual((out.path/"config.json").read_bytes(),(p/"config.json").read_bytes())
        index.write_text(json.dumps(dict(weight_map={"W0":"1.safetensors","W1":"0.safetensors"})))
        with self.assertRaises(WorkshopError):
            open_model(p)

    @unittest.skipUnless(has("gguf"),"GGUF extra")
    def test_gguf(self):
        import gguf
        p=self.home/"x.gguf"
        w=gguf.GGUFWriter(p,"llama")
        types=["F32","F16","Q4_0","Q8_0","Q4_1","Q5_0","Q5_1","BF16"]
        for t in types:
            qt=gguf.GGMLQuantizationType[t]
            w.add_tensor(t,gguf.quantize(self.w,qt),raw_dtype=qt)
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
        out=self.roundtrip(p,types)
        for k in types[2:-1]:
            block=gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType[k]][1]
            self.assertEqual(open_model(p).raw(k)[block:],out.raw(k)[block:])

    @unittest.skipUnless(has("torch"),"PyTorch extra")
    def test_torch(self):
        import torch
        p=self.home/"torch.pt"
        a=torch.arange(5)
        torch.save(dict(head=torch.from_numpy(self.w),zero=torch.tensor(0),a=a,b=a,
                        brain=torch.from_numpy(self.w).to(torch.bfloat16)),p)
        with self.assertRaises(WorkshopError):
            open_model(p)
        out=self.roundtrip(p,["head","brain"])
        self.assertFalse(out.slots["b"].editable)
        self.assertEqual(out.info["aliases"],[["a","b"]])

    @unittest.skipUnless(has("onnx") and has("onnxruntime"),"ONNX and ONNX Runtime extras")
    def test_onnx(self):
        import onnx
        import onnxruntime as ort
        from onnx import helper as oh
        def run(p):
            session=ort.InferenceSession(str(p),providers=["CPUExecutionProvider"])
            return session.run(None,{"x":np.ones((1,3),np.float32)})[0]
        for external in (False,True):
            p=self.home/f"net-{external}.onnx"
            graph=oh.make_graph([oh.make_node("MatMul",["x","weight"],["y"])],"classifier",
                    [oh.make_tensor_value_info("x",1,[None,3])],
                    [oh.make_tensor_value_info("y",1,[None,32])],
                    initializer=[onnx.numpy_helper.from_array(self.w,"weight")])
            model=oh.make_model(graph,opset_imports=[oh.make_opsetid("",16)],ir_version=8)
            onnx.save_model(model,p,save_as_external_data=external,all_tensors_to_one_file=True,
                            location="model.data",size_threshold=0)
            before=run(p)
            out=self.roundtrip(p,["weight"])
            after=run(out.path)
            self.assertAlmostEqual(float((after-before)[0,1]),2.5,places=5)
            np.testing.assert_array_equal(run(p),before)

    @unittest.skipUnless(has("h5py"),"HDF5 extra")
    def test_hdf(self):
        import h5py
        p=self.home/"custom.weights.h5"
        with h5py.File(p,"w")as h:
            h["layer/weight"]=self.w
            h["layer"].attrs["name"]="learned"
            h["optimizer/moment"]=self.w
        out=self.roundtrip(p,["layer/weight"])
        self.assertFalse(out.slots["optimizer/moment"].editable)
