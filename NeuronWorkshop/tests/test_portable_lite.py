"""Native LiteRT inference before and after edits, including fixed per-channel scales."""
from pathlib import Path
import tempfile
import unittest
import importlib.util

import numpy as np

from workshop_core import Project,preview,evaluate
from workshop_core.common import WorkshopError
from workshop_core.history import undo
from workshop_core.evaluation import replay_check
from workshop_core.diagnostics import inspect_tensor
from workshop_core.runners import runner_from_config
from workshop_core.lite import Affine
from workshop_core.streaming import section

installed=all(importlib.util.find_spec(k)is not None for k in ("tflite","ai_edge_litert","flatbuffers"))


def build(path,*,quantized=False,shared=False):
    from ai_edge_litert import schema_py_generated as s
    import flatbuffers
    m=s.ModelT()
    m.version=3
    m.description=b"Portable linear example"
    code=s.OperatorCodeT()
    code.builtinCode=code.deprecatedBuiltinCode=s.BuiltinOperator.FULLY_CONNECTED
    code.version=4 if quantized else 1
    m.operatorCodes=[code]
    m.buffers=[s.BufferT(),s.BufferT()]
    kernel=np.diag([64,16]).astype("i1")if quantized else np.diag([1,.5]).astype("<f4")
    m.buffers[1].data=np.frombuffer(kernel.tobytes(),np.uint8)
    def tensor(name,shape,idx,scales):
        t=s.TensorT()
        t.type=s.TensorType.INT8 if quantized else s.TensorType.FLOAT32
        t.buffer=idx
        t.name=name.encode()
        t.shape=shape
        t.hasRank=True
        if not idx:t.shapeSignature=[-1,2]
        if quantized:
            q=s.QuantizationParametersT()
            q.scale=scales
            q.zeroPoint=[0]*len(scales)
            q.quantizedDimension=0
            t.quantization=q
        return t
    g=s.SubGraphT()
    m.subgraphs=[g]
    g.inputs=[0]
    g.outputs=[2]
    g.tensors=[tensor("input",[1,2],0,[.125]),tensor("layer/kernel",[2,2],1,[1/64,1/32]),
               tensor("output",[1,2],0,[.125])]
    if shared:g.tensors.append(tensor("other",[2,2],1,[1/64,1/32]))
    op=s.OperatorT()
    op.inputs=[0,1,-1]
    op.outputs=[2]
    op.builtinOptionsType=s.BuiltinOptions.FullyConnectedOptions
    op.builtinOptions=s.FullyConnectedOptionsT()
    g.operators=[op]
    b=flatbuffers.Builder(1024)
    b.Finish(m.Pack(b),file_identifier=b"TFL3")
    path.write_bytes(bytes(b.Output()))


class Temp(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root=Path(t.name)


class Format(Temp):
    def test_npy(self):
        w=np.arange(12,dtype="f8").reshape(3,4)
        p=self.root/"weight.npy"
        np.save(p,w)
        j=Project(p,self.root/"saved")
        r=j.stage(dict(edits=[dict(target="array",op="add",slice=[1,2],value=.25)]))
        j.bake(r,self.root/"out",weights_only=True)
        expect=w.copy()
        expect[1,2]+=.25
        np.testing.assert_array_equal(np.load(self.root/"out"/"model"/p.name),expect)
        self.assertTrue(undo(self.root/"out",j.root,self.root/"old")["exact_files"])
        np.save(self.root/"object.npy",np.array([None]))
        with self.assertRaises(WorkshopError):Project(self.root/"object.npy",self.root/"never")
        np.save(self.root/"fortran.npy",np.asfortranarray(w))
        with self.assertRaises(WorkshopError):Project(self.root/"fortran.npy",self.root/"never")

    def test_tiles(self):
        w=Affine("q",(3,4,5),"I8","model.tflite",14,60,scales=(.125,.5,.25,.0625),
                 zero=(2,0,-2,-3),step=5)
        raw=np.arange(60,dtype="i1").tobytes()
        expected=w.decode(raw)
        actual=[]
        for i in range(0,60,7):
            part=raw[i:i+7]
            t=section(w,len(part),i)
            actual.extend(t.decode(part))
            self.assertEqual(t.encode(t.decode(part),part),part)
        np.testing.assert_array_equal(expected.ravel(),actual)


@unittest.skipUnless(installed,"needs tflite and ai-edge-litert")
class Integrations(Temp):
    def trial(self,integer):
        path=self.root/"model.tflite"
        build(path,quantized=integer)
        native=runner_from_config({"type":"tflite"})
        j=Project(path,self.root/"project")
        name="layer/kernel"
        np.testing.assert_array_equal(j.read(name),np.diag([1,.5]))
        original=path.read_bytes()
        self.assertEqual(j.model.inspect()["editable"],1)
        panel=dict(cases=[dict(id="hard",input=[1,1],accept=[1]),
                          dict(id="keep",input=[0,1],accept=[1])],batches=[1,2])
        def plan(v):return dict(edits=[dict(target=name,op="add",slice=[1,1],value=v)],
                                limits=dict(erased=0,collateral=0))
        rev=j.stage(plan(1.))
        trace=preview(j,rev,dict(inputs=[[1,1],[0,1]],batch_size=2),native)
        self.assertTrue(trace["rows"][0]["different"])
        report=evaluate(j,rev,panel,native)
        self.assertEqual(report["summary"]["gains"],["hard"])
        self.assertEqual(report["summary"]["losses"],[])
        out=self.root/"export"
        j.bake(rev,out,evidence=report,replay=replay_check(report,native))
        self.assertEqual(path.read_bytes(),original)
        self.assertEqual(len(original),(out/"model"/path.name).stat().st_size)
        self.assertTrue(undo(out,j.root,self.root/"original")["exact_files"])
        self.assertEqual(inspect_tensor(j,name,rev,against="base")["changed"],1)
        if integer:
            self.assertEqual(sum(a!=b for a,b in zip(original,(out/"model"/path.name).read_bytes())),1)
            with self.assertRaisesRegex(WorkshopError,"range"):j.stage(plan(50))
            with self.assertRaises(WorkshopError):j.stage(plan(.001))

    def test_native_f32(self):self.trial(False)
    def test_native_int8(self):self.trial(True)
    def test_shared_locked(self):
        path=self.root/"shared.tflite"
        build(path,shared=True)
        j=Project(path,self.root/"ws")
        self.assertEqual(j.model.inspect()["editable"],0)
        with self.assertRaises(WorkshopError):j.stage(dict(edits=[dict(target="layer/kernel",op="add",value=1)]))
