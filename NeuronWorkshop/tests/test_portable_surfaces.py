"""Storage precision, margin attribution and real cross-runtime tiling checks."""
from pathlib import Path
from types import SimpleNamespace
import importlib.util as util
import io
import tempfile
import unittest

import numpy as np
from workshop_lab.vision import binary, changeatlas, margintrail, readout

TORCH = bool(util.find_spec("torch"))
GRAPH = all(util.find_spec(k) for k in ("onnx","onnxruntime"))
SCORE = GRAPH and util.find_spec("scipy")


class Audit(unittest.TestCase):
    def test_storage(self):
        arr=np.array([[0,0,0],[2,1,0],[np.nan,0,0],[0,0,-1]],dtype="<f4")
        layout=binary.Layout("a",(4,3),1,48,"F32","model")
        for stripe in [2,12,1000]:
            stats=binary.stream_metrics(io.BytesIO(b"0"+arr.tobytes()),layout,2,8,
                  lambda x,n,w:np.frombuffer(x,dtype="<f4"),stripe=stripe)
            self.assertEqual((stats["dead_channels"],stats["active"],stats["invalid"]),(1,3,1))
            self.assertFalse(stats["exact_fp16"])
        with self.assertRaises(ValueError):binary.stream_metrics(None,layout,0,1,lambda *args:None)
        self.assertTrue(np.isnan(binary.e4m3(127)))
        if util.find_spec("ml_dtypes"):
            import ml_dtypes as ml
            b=np.arange(256,dtype=np.uint8)
            np.testing.assert_equal(np.array([binary.e4m3(k)for k in b]),b.view(ml.float8_e4m3fn).astype(float))

    def test_change(self):
        rows=changeatlas.measurements([[.99,1.01],[1.01,.99],[.98,.98]],1,.2)
        self.assertEqual((rows[1]["helped"],rows[1]["harmed"]),(1,1))
        self.assertEqual(changeatlas.nondominated(rows),[2])
        seq=[(str(i),str(i+1),[dict(key="p",loss=t,group="vision")])
             for i,t in enumerate([.89,1.3,.5,None,.7,1.4])]
        info=margintrail.audit(seq,1,.1)
        event=info["cases"]["p"]
        self.assertEqual(event["first_harm"],1)
        self.assertEqual(event["recoveries"],[2,4])
        self.assertEqual(event["current_since"],5)
        self.assertTrue(event["volatile"])

    def test_resize(self):
        pixels=np.array([[255,0],[255,0]],dtype=np.uint8)
        out=readout.resize(pixels,3,3)
        np.testing.assert_allclose(out[0],[255,127.5,0])
        self.assertEqual(readout.resample(pixels[...,None],5,4).shape,(4,5,1))

    @unittest.skipUnless(SCORE,"ONNX, SciPy")
    def test_channel_screen_matches_every_stored_edit(self):
        from workshop_lab.vision import channel, guardedit, marginmap, scorefold
        from onnx import helper as h,numpy_helper as nh
        rng=np.random.default_rng(14)
        x=rng.normal(size=(27,5)).astype("f")
        w=rng.normal(size=(4,5)).astype("f")
        b=rng.normal(size=4).astype("f")
        y=rng.integers(0,4,size=len(x))
        g=h.make_graph([h.make_node("Gemm",["xx","matrix","offset"],["original"],transB=1)],
              "model",[h.make_tensor_value_info("xx",1,[None,5])],[h.make_tensor_value_info("original",1,[None,4])],
              initializer=[nh.from_array(w,"matrix"),nh.from_array(b,"offset")])
        graph=h.make_model(g,ir_version=9,opset_imports=[h.make_opsetid("",17)]).SerializeToString()
        def run(raw):return guardedit.infer(raw,x)
        before=run(graph)
        old=before.argmax(axis=1)
        edits,single,pairs,_=channel.search(before,x,w,y,scales=(.375,1.5),batch=3)
        self.assertEqual(len(pairs),40)
        self.assertIn("guarded",channel.shortlist(edits,single,pairs))
        for row in single+pairs:
            ids=row[:-3]
            new=run(channel.modify(graph,[edits[i]for i in ids])).argmax(axis=1)
            fixed=sum((old!=y)&(new==y))
            lost=sum((old==y)&(new!=y))
            self.assertEqual(tuple(row[-3:]),(fixed,lost,sum(old!=new)))
        scaled=run(scorefold.calibrated(graph,1.25))
        np.testing.assert_allclose(scaled,before*1.25,atol=2e-6)
        bank=SimpleNamespace(y=y,slices=np.arange(len(y))%3,groups=np.arange(len(y))//3)
        self.assertEqual(scorefold.measure(before,scaled,bank)["changed"],0)
        self.assertEqual(scorefold.interval(before,scaled,bank,draws=8)["groups"],9)
        for row in marginmap.leave_one(scaled,x,w/4,y):
            exact=scaled.copy()
            i,j=row["row"],row["col"]
            exact[:,i]-=x[:,j]*w[i,j]/4
            self.assertEqual(int(np.count_nonzero(old!=exact.argmax(1))),row["changed"])
        with self.assertRaises(ValueError):marginmap.leave_one(scaled,x,w/4,y[:,None])

    @unittest.skipUnless(GRAPH,"ONNX and ONNX Runtime")
    def test_named_onnx_io(self):
        from onnx import helper as h
        x=np.arange(5*89*3,dtype=np.uint8).reshape(5,89,3)
        with tempfile.TemporaryDirectory()as temp:
            p=Path(temp)/"rgb.onnx"
            for layout,shape in [("NHWC",[1,5,11,3]),("NCHW",[None,3,5,11])]:
                io_spec=lambda key:h.make_tensor_value_info(key,1,shape)
                graph=h.make_graph([h.make_node("Identity",["image"],["copy"])],"frame",[io_spec("image")],[io_spec("copy")])
                p.write_bytes(h.make_model(graph,ir_version=9,opset_imports=[h.make_opsetid("",17)]).SerializeToString())
                model=readout.graph(p)
                for frame in (x,x[:,:4]):
                    views=readout.direct(model,frame,layout=layout,batch=3,scale=1/255,offset=0)
                    for view in views:np.testing.assert_array_equal(view,frame)
                if TORCH and layout=="NCHW":
                    import torch
                    from workshop_lab.vision import inferenceguard as guard
                    net=torch.nn.Identity().eval()
                    net.register_buffer("bias",torch.zeros(1,dtype=torch.bfloat16))
                    net.register_buffer("count",torch.zeros((),dtype=torch.long))
                    data=np.stack([x,x//2,255-x])
                    def predict(model,batch,flip):
                        return model(batch.float()/255.)
                    marker=guard.probe(net,predict,data,p,"cpu",scale=1/255,offset=0)
                    self.assertEqual(marker["onnx_byte_delta"],0)
                    net.count.add_(1)
                    with self.assertRaises(ValueError):guard.finish(net,marker)
                    with self.assertRaises(ValueError):
                        guard.probe(net,lambda m,b,f:b.float()/255. if len(b)>1 else b.float()*0,data,p,"cpu",scale=1/255,offset=0)
