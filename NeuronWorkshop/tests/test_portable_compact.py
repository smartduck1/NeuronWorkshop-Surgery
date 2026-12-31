"""Compact speech filters and general ONNX tensors using actual model and sample dimensions."""
import importlib.util,unittest,tempfile
from pathlib import Path
import numpy as np
from workshop_core import ArchiveProject
from workshop_core.resident import checkout
from workshop_lab.vision.store import fragments
from wsp_tools.wsp_live_surgery import LiveChain

def model(width=20,bins=9,mel=5,active=False):
    import onnx
    from onnx import helper as h,numpy_helper as nh
    rng=np.random.default_rng(47)
    weights=[]
    for key in ("real","imag"):
        a=rng.normal(size=(bins,1,width)).astype("f")
        if not active:a[:,:,:3]=0;a[:,:,-3:]=0
        weights.append(nh.from_array(a,key))
    s=rng.normal(size=(mel,bins)).astype("f")
    s[:,[0,-1]]=0
    weights.append(nh.from_array(s,"proj"))
    nodes=[h.make_node("Conv",["wave","real"],["c"],kernel_shape=[width],strides=[2]),
           h.make_node("Mul",["c","c"],["c2"]),
           h.make_node("Conv",["wave","imag"],["s"],kernel_shape=[width],strides=[2]),
           h.make_node("Mul",["s","s"],["s2"]),
           h.make_node("Add",["c2","s2"],["mag"]),
           h.make_node("MatMul",["proj","mag"],["mel"])]
    graph=h.make_graph(nodes,"bank",[h.make_tensor_value_info("wave",1,[None,1,None])],
                [h.make_tensor_value_info("mel",1,[None,mel,None])],initializer=weights)
    return h.make_model(graph,opset_imports=[h.make_opsetid("",18)],ir_version=9).SerializeToString()


def dense():
    from onnx import helper as h,numpy_helper as nh
    rng=np.random.default_rng(72)
    fixed=rng.normal(size=(1,128)).astype("f")
    w=np.repeat(fixed,100,axis=0)
    w[0,0]=-0.
    w[-1,-1]=.5
    g=h.make_graph([h.make_node("MatMul",["sensors","spread"],["answer"])],"repeating",
            [h.make_tensor_value_info("sensors",1,[None,100])],
            [h.make_tensor_value_info("answer",1,[None,128])],initializer=[nh.from_array(w,"spread")])
    return h.make_model(g,opset_imports=[h.make_opsetid("",18)],ir_version=9).SerializeToString()


@unittest.skipUnless(all(importlib.util.find_spec(x)for x in ("onnx","onnxruntime")),"ONNX")
class Graph(unittest.TestCase):
    def setUp(self):
        from workshop_lab.device import lossless,front
        self.compact=lossless
        self.audio=front
        t=tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.folder=Path(t.name)
    def test_sharing_and_packing(self):
        raw=dense()
        self.assertEqual(b"".join(fragments(raw)),raw)
        self.assertGreater(len(list(fragments(raw))),1)
        packed,audit=self.compact.pack(raw,targets=["spread"],require_smaller=True)
        self.assertLess(len(packed),len(raw)//10)
        self.assertEqual(audit["spread"]["exceptions"],2)
        inputs=[(str(i),dict(sensors=np.random.default_rng(i).normal(size=(i,100)).astype("f")))for i in (1,5,12)]
        self.assertTrue(self.audio.compare(raw,packed,inputs)["exact"])
        self.assertFalse(self.audio.compare(raw,packed,inputs)["peak"])
        with self.assertRaises(ValueError):self.compact.pack(raw,targets={"spread":"sparse"},require_smaller=True)
        with self.assertRaises(ValueError):self.compact.pack(raw,targets=["absent"])
        with self.assertRaises(ValueError):self.audio.compare(raw,packed,[])
    def test_structural_revision(self):
        p=self.folder
        model_file=p/"readout.onnx"
        model_file.write_bytes(dense())
        j=ArchiveProject(model_file,p/"archive")
        examples=[dict(id=str(i),input=(np.arange(100)+i).tolist())for i in range(4)]
        out=LiveChain.compact_graph(j,dict(candidates=[dict(targets=["spread"]),
            dict(targets={"spread":"sparse"}),dict(targets=["missing"])],examples=examples))
        self.assertEqual(out["report"]["selected"],0)
        self.assertTrue(out["report"]["options"][0]["checks"]["exact"])
        self.assertFalse(out["report"]["options"][1]["eligible"])
        with checkout(j,out["revision"])as path:
            self.assertEqual(path.stat().st_size,out["report"]["after_bytes"])
        self.assertEqual(model_file.read_bytes(),dense())
        none=LiveChain.compact_graph(j,dict(candidates=[dict(targets={"spread":"sparse"})]))
        self.assertIsNone(none["revision"])
        self.assertEqual(len(j.ledger.list()),1)
        j.bake(out["revision"],p/"packed",weights_only=True)
    def test_filter_geometry(self):
        raw=model()
        controls=dict(filters=["real","imag"],projection="proj")
        candidate=self.audio.trim(raw,3,1,True,**controls)
        inputs=[(str(n),{"wave":np.random.default_rng(n).uniform(size=(2,1,n)).astype("f")})
                   for n in [20,21,27,128]]
        a=self.audio.compare(raw,candidate,inputs)
        self.assertEqual(a["matched"],a["peak"]==0)
        self.assertEqual(a["exact"],all(r["exact"]for r in a["records"]))
        self.assertEqual(len(a["records"]),4)
        # Constant reconstruction and a different implementation of convolution
        # are distinct experiments. Measure rounding on the native graph.
        b,_=self.compact.pack(raw,targets={"real":"cosine","imag":"sine","proj":"sparse"})
        self.assertTrue(self.audio.compare(raw,b,inputs)["exact"])
        with self.assertRaisesRegex(ValueError,"taps"):self.audio.trim(model(active=True),3,**controls)
        with self.assertRaises(ValueError):self.audio.trim(model(),11,**controls)
        with self.assertRaises(ValueError):self.audio.trim(model(),2,1,False,filters=["absent","imag"])
        with self.assertRaises(ValueError):self.audio.trim(model(),2,1,False,filters=["imag","imag"])
    def test_probe_stimulus(self):
        probes=list(self.audio.edge())
        self.assertEqual(len(probes),len(set(k for k,x in probes)))
        self.assertEqual(self.audio.fp([probes[0][1]]),self.audio.fp([next(self.audio.edge())[1]]))
    @unittest.skipUnless(importlib.util.find_spec("soundfile"),"soundfile")
    def test_sound(self):
        import soundfile as sf
        p=self.folder
        sf.write(p/"mix.wav",np.ones(5000)*.03,8000)
        sample=list(self.audio.sound(p,1,rate=8000,lengths=(300,)))[0][1]
        self.assertEqual(sample.shape,(1,300))
        with self.assertRaises(ValueError):list(self.audio.sound(p,1))
        folder=p/"dialect"
        (folder/"test").mkdir(parents=True)
        sf.write(folder/"test/take.flac",np.ones(5000)*.02,8000)
        (folder/"test.tsv").write_text("one\ttake.flac\n")
        self.assertEqual(next(self.audio.sound(p,1,rate=8000,lengths=(100,)))[0],"dialect-0")
        (folder/"test.tsv").write_text("one\t../../outside.flac\n")
        with self.assertRaises(ValueError):list(self.audio.sound(p,1,rate=8000,lengths=(100,)))
