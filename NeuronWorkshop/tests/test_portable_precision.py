"""Distortion is measured separately from runtime conformance and task correctness."""
from pathlib import Path
import importlib.util
import itertools
import tempfile
import unittest
import numpy as np

from workshop_core.archive import ArchiveProject,undo_archive
from workshop_core.common import WorkshopError
from workshop_core import evaluate
from workshop_core.evaluation import replay_check
from workshop_core.runners import OnnxRuntime
from wsp_tools import mixed_quant_export as mixed


class Packing(unittest.TestCase):
    def test_frontier_against_exhaustive(self):
        r=np.random.default_rng(307)
        for _ in range(10):
            options={str(i):[dict(bytes=int(r.integers(5,36)),penalty=float(r.integers(0,30))) for j in range(4)]
                     for i in range(5)}
            oracle=min((sum(v["penalty"]for v in choices),sum(v["bytes"]for v in choices))
                   for choices in itertools.product(*options.values()) if sum(v["bytes"]for v in choices)<=103)
            actual=mixed.allocate(options,103)
            self.assertEqual((actual["penalty"],actual["bytes"]),oracle)
        with self.assertRaisesRegex(WorkshopError,"fits"):
            mixed.allocate(options,1)
        with self.assertRaises(ValueError):
            mixed.allocate({"q":[dict(bytes=2,penalty=np.nan)]},2)

    def test_calibration_excludes_inactive_distortion(self):
        w=np.array([[1,1e-6,.03],[2,-1e-7,.02]],np.float32)
        m=mixed.candidates(w,choices=["INT4"],samples=np.eye(3)[[0]])
        self.assertLess(m[0]["mse"],1e-12)
        self.assertGreater(m[0]["erased"],0)
        with self.assertRaisesRegex(WorkshopError,"choice"):mixed.candidates(w,choices=["INT4"],max_erased=0)
        self.assertEqual(mixed.candidates(w,choices=["INT4","F32"],max_abs=0.)[0]["method"],"F32")


@unittest.skipUnless(importlib.util.find_spec("onnx")and importlib.util.find_spec("onnxruntime"),"ONNX graph extras")
class Actual(unittest.TestCase):
    def setUp(self):
        import onnx
        from onnx import helper as h,TensorProto as T,numpy_helper as nh
        self.onnx=onnx
        r=np.random.default_rng(47)
        self.w=r.normal(size=(33,35)).astype("f4")
        self.b=r.normal(size=35).astype("f4")
        self.x=r.normal(size=(13,33)).astype("f4")
        g=h.make_graph([h.make_node("MatMul",["x","matrix"],["undone"]),
                        h.make_node("Add",["undone","offset"],["y"])],
             "calibrated readout",[h.make_tensor_value_info("x",T.FLOAT,[None,33])],
             [h.make_tensor_value_info("y",T.FLOAT,[None,35])],
             [nh.from_array(self.w,"matrix"),nh.from_array(self.b,"offset")])
        self.raw=h.make_model(g,opset_imports=[h.make_opsetid("",21)],ir_version=10).SerializeToString()

    def test_real_engine_including_odd_nibbles(self):
        import onnxruntime as ort
        opts=ort.SessionOptions()
        opts.intra_op_num_threads=1
        for m in ("F16","INT8","INT4"):
            with self.subTest(method=m):
                data,r=mixed.build_mixed(self.raw,dict(weights=dict(matrix=dict(axis=1,choices=[m],samples=self.x))))
                self.assertLess(len(data),len(self.raw))
                self.assertFalse(r["graded"])
                expected=self.x@mixed._convert(self.w,m,1)[2]+self.b
                s=ort.InferenceSession(data,opts,providers=["CPUExecutionProvider"])
                actual=s.run(None,{"x":self.x})[0]
                np.testing.assert_allclose(actual,expected,rtol=2.e-5,atol=2.e-5)

    def test_file_bound_and_unsupported_graph(self):
        with self.assertRaisesRegex(WorkshopError,"complete file"):
            mixed.build_mixed(self.raw,dict(weights=dict(matrix=dict(choices=["INT4"])),max_file_bytes=10))
        a=self.onnx.load_model_from_string(self.raw)
        a.opset_import[0].version=18
        with self.assertRaisesRegex(WorkshopError,"opset"):
            mixed.build_mixed(a.SerializeToString(),dict(weights=dict(matrix=dict(choices=["INT4"]))))

    def test_stage_finish_replay_and_reconstruct(self):
        with tempfile.TemporaryDirectory()as name:
            here=Path(name)
            file=here/"network.onnx"
            file.write_bytes(self.raw)
            p=ArchiveProject(file,here/"h")
            plan=dict(weights=dict(matrix=dict(choices=["F32","F16","INT8","INT4"],axis=1)),budget=1400)
            trial=mixed.stage_mixed(p,plan)
            self.assertEqual(trial["report"]["selected"]["matrix"]["method"],"INT8")
            engine=OnnxRuntime(task="values")
            ref=self.x@self.w+self.b
            panel=dict(min_gains=0,batches=[1,7],cases=[
                dict(id=str(i),input=x.tolist(),grade="rmse",accept=[y.tolist()],tolerance=.20)
                for i,(x,y) in enumerate(zip(self.x,ref))])
            evidence=evaluate(p,trial["revision"],panel,engine)
            self.assertTrue(evidence["summary"]["eligible"])
            self.assertFalse(evidence["summary"]["gains"])
            p.bake(trial["revision"],here/"delivery",evidence=evidence,replay=replay_check(evidence,engine))
            file.unlink()
            undo_archive(here/"delivery",here/"h",here/"result")
            self.assertEqual(next((here/"result").rglob("*.onnx")).read_bytes(),self.raw)
