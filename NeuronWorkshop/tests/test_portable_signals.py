"""Instrumented host and donor networks. Event pairing is independent of row order."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
import importlib.util
import numpy as np

from workshop_core.campaign import Campaign
from workshop_core.common import WorkshopError
from workshop_core.history import Project
from workshop_core.runners import OnnxRuntime,Sequential
from workshop_core.signals import capture,pair
from workshop_core.wiring import propose,compile_groups


class Collected(unittest.TestCase):
    def setUp(self):
        d=tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.path=Path(d.name)
        self.base=self.path/"net.npz"
        self.other=self.path/"candidate.npz"
        np.savez(self.base,embed=np.array([[1.,1.,.4],[-3.,2.,-2.]]),up=np.eye(2),down=np.diag([1.,.5]))
        np.savez(self.other,embed=np.array([[1.,1.,.4],[-3.,2.,-2.]]),up=np.eye(2)[::-1],down=np.diag([1.,1.5])[:,::-1])
        self.a=Project(self.base,self.path/"p")
        self.b=Project(self.other,self.path/"q")
        self.la,self.lb=self.path/"capture-a",self.path/"capture-b"
        self.out=self.path/"aligned"
        self.run=Sequential([dict(weight=k)for k in ("embed","up","down")],trace=True)
        samples=np.random.default_rng(346).normal(size=(64,3))
        self.cases=[dict(id=f"row_{i}",split="fit" if i<32 else "check",input=x.tolist())
                    for i,x in enumerate(samples)]
        self.plan=dict(layers=["@input","0.embed","2.down"],batches=[1,4,9],cases=self.cases)
        block=dict(up="up",down="down",activation="linear")
        self.sites=dict(sites=[dict(host=block,donor=block,host_layer="0.embed",donor_layer="0.embed",
                                    match=dict(count=2),strength=1.)])

    def both(self):
        x=capture(self.a,"base",self.plan,self.run,self.la)
        self.assertEqual(x["passes"],6)
        self.assertEqual(x["layers"]["@input"],3)
        capture(self.b,"base",self.plan|dict(cases=self.cases[::-1]),self.run,self.lb)

    def test_fit_check_align_wire_and_validate(self):
        self.both()
        data=pair(self.la,self.lb,self.sites,self.out)
        self.assertEqual(data["excluded"],64)
        proposed=propose(self.a,self.other,data["plan"])
        self.assertEqual(len(proposed["campaign"]["groups"]),1)
        self.assertTrue(all(m["passes"] for m in proposed["sites"][0]["matches"]))
        rev=compile_groups(self.a,proposed)
        with self.assertRaisesRegex(WorkshopError,"Wrong host"):
            propose(self.a,self.other,data["plan"],parent=rev)
        with self.assertRaisesRegex(WorkshopError,"Wrong host"):
            propose(self.a,self.base,data["plan"])
        # Observations from both choice and check rows are excluded from validation.
        for ix in (4,58):
            v=dict(cases=[dict(id="a",input=self.cases[ix]["input"],accept=[0])],split="validation")
            with self.assertRaisesRegex(WorkshopError,"overlap"):
                Campaign(self.a,self.path/"search",proposed["campaign"],v,self.run)

    def test_posthoc_switch_and_wrong_source(self):
        self.both()
        with (self.lb/"layer-0001.npy").open("ab")as f:f.write(b"bad")
        with self.assertRaisesRegex(WorkshopError,"Damaged"):
            pair(self.la,self.lb,self.sites,self.out)
        self.assertFalse(self.out.exists())
        self.cases[34]["source"]=self.cases[2]["id"]
        with self.assertRaisesRegex(WorkshopError,"source"):
            capture(self.a,"base",self.plan,self.run,self.out)

    def test_pair_cross_modal_only_when_explicit(self):
        capture(self.a,"base",self.plan,self.run,self.la)
        plan=copy.deepcopy(self.plan)
        for v in plan["cases"]:v["input"][0]+=.003
        capture(self.b,"base",plan,self.run,self.lb)
        with self.assertRaisesRegex(WorkshopError,"differ"):
            pair(self.la,self.lb,self.sites,self.out)
        result=pair(self.la,self.lb,self.sites,self.out,different_inputs=True)
        self.assertEqual(result["excluded"],128)

    def test_no_averaging_out_drift(self):
        class Noisy(Sequential):
            def __call__(self,path,req):
                r=super().__call__(path,req)
                if req["batch_size"]>1:r["rows"][0]["trace"][0]["values"][0]+=.1
                return r
        with self.assertRaisesRegex(WorkshopError,"Unstable"):
            capture(self.a,"base",self.plan,Noisy(self.run.layers,trace=True),self.la)
        self.assertFalse(self.la.exists())

    @unittest.skipUnless(importlib.util.find_spec("onnx")and importlib.util.find_spec("onnxruntime"),
                         "ONNX runtime")
    def test_onnx_intermediate_from_external_weights(self):
        import onnx
        from onnx import TensorProto as T,helper as h,numpy_helper as nh
        graph=h.make_graph([h.make_node("MatMul",["x","matrix"],["projection"]),
                            h.make_node("Relu",["projection"],["activation"]),
                            h.make_node("Add",["activation","bias"],["y"])],
                    "feature probe",[h.make_tensor_value_info("x",T.FLOAT,[None,3])],
                    [h.make_tensor_value_info("y",T.FLOAT,[None,2])],
                    [nh.from_array(np.arange(6,dtype="f4").reshape(3,2),"matrix"),
                     nh.from_array(np.array([5,-6],dtype="f4"),"bias")])
        file=self.path/"study.onnx"
        proto=h.make_model(graph,opset_imports=[h.make_opsetid("",18)],ir_version=9)
        onnx.save_model(proto,file,save_as_external_data=True,location="blob.bin",
                        size_threshold=0,all_tensors_to_one_file=True)
        j=Project(file,self.path/"graph")
        runtime=OnnxRuntime(layers=["projection","activation","y"])
        capture(j,"base",self.plan|dict(layers=["projection","activation","y"]),runtime,self.out)
        got=np.load(self.out/"layer-0000.npy")
        expected=np.array([c["input"]for c in self.cases],dtype="f4")@np.arange(6,dtype="f4").reshape(3,2)
        np.testing.assert_allclose(got,expected,atol=1e-6)
        np.testing.assert_allclose(np.load(self.out/"layer-0002.npy"),np.maximum(0,expected)+[5,-6],atol=1e-6)
        j.verify_base()
