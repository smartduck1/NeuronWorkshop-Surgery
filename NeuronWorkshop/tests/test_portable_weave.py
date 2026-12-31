"""Isolated source fragments and physically connected real tensors, including convolution."""
from pathlib import Path
import importlib.util,tempfile,unittest
import numpy as np
from workshop_core import Project,open_model
from workshop_core.weave import build,connect,groups,influence
from wsp_tools.wsp_frankenstining import Frankenstein
from workshop_core.common import load
from workshop_core.history import undo
from workshop_core.resident import checkout
from workshop_core.runners import runner_from_config

HAS=all(importlib.util.find_spec(mod)for mod in ("onnx","onnxruntime"))


class Stack(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.p=p=Path(temp.name)
        np.savez(p/"a.npz",a=np.array([[1,-1]],dtype="f"),out=np.array([[1,2]],dtype="f"))
        np.savez(p/"b.npz",b=np.eye(2,dtype="f"),out=np.eye(2,dtype="f"),bias=np.array([1,0],dtype="f"))
        self.plan=dict(streams=[dict(name="a",model="a.npz",layers=[dict(weight="a",transpose=True),dict(weight="out")]),
                                dict(name="b",model="b.npz",layers=[dict(weight="b",bias="bias"),dict(weight="out")])],
                      layers=[dict(activation="relu"),{}],format="npz")
        self.links=dict(links=[dict(stage=0,source="a",target="b",name="first",value=[[3],[-1]]),
                               dict(stage=1,source="b",target="a",name="second",value=[[1,-2]])])
        self.samples=dict(a=[[1],[-2],[5],[4]],b=[[-1,2],[2,1],[-2,3],[0,2]])
    def test_numpy(self):
        p=self.p
        result=build(self.plan,p/"combined",source_dir=p)
        j=Project(p/"combined"/result["model"],p/"edits")
        layout=p/"combined"/"layout.json"
        rev=connect(j,layout,self.links)["revision"]
        self.assertEqual(len(groups(j,layout,self.links)["groups"]),2)
        x=j.read("stage.0.weight",rev)
        np.testing.assert_array_equal(x,[[1,0,0],[-1,0,0],[3,1,0],[-1,0,1]])
        np.testing.assert_array_equal(j.read("stage.1.weight",rev)[0],[1,2,1,-2])
        audit=influence(j,layout,rev,self.samples)
        self.assertEqual(audit["new_dependencies"],[["a","b"],["b","a"]])
        self.assertEqual(audit["before"][2]["rms"],0.)
        proposal=dict(self.links)
        with self.assertRaisesRegex(ValueError,"protected"):
            connect(j,layout,proposal,guards={"stage.0.weight":[[1,0,0]]})
        self.assertEqual(len(j.ledger.list()),1)
        self.assertIsNotNone(runner_from_config(load(p/"combined"/"runtime.json")))
        with self.assertRaises(ValueError):groups(j,layout,dict(links=[dict(self.links["links"][0],target="a")]))
        with self.assertRaises(ValueError):
            groups(j,layout,dict(links=[dict(self.links["links"][0],outputs=[0,1])]))
    def test_shared_surgery_path(self):
        p=self.p
        result=Frankenstein.combine(self.plan,p/"fusion",source_dir=p)
        j=Project(p/"fusion"/result["model"],p/"stages")
        layout=p/"fusion"/"layout.json"
        r1=Frankenstein.connect(j,layout,dict(links=self.links["links"][:1]))["revision"]
        r2=Frankenstein.connect(j,layout,dict(links=self.links["links"][1:]),parent=r1)["revision"]
        one=Frankenstein.influence(j,layout,r1,self.samples)
        two=Frankenstein.influence(j,layout,r2,self.samples,against=r1)
        self.assertEqual(one["new_dependencies"],[["a","b"]])
        self.assertEqual(two["new_dependencies"],[["b","a"]])
        self.assertEqual(Frankenstein(j,p/"b.npz",parent=r2).parent,r2)
        with self.assertRaises(ValueError):
            Frankenstein(j,p/"b.npz",parent="unknown")

    def test_ambiguity(self):
        p=self.p
        self.plan["streams"][1]["name"]="A"
        with self.assertRaises(ValueError):build(self.plan,p/"bad",source_dir=p)
        self.assertFalse((p/"bad").exists())
        self.plan["streams"][1]["name"]="second"
        self.plan["streams"][0]["layers"][0]["transpose"]=False
        with self.assertRaises(ValueError):build(self.plan,p/"bad",source_dir=p)
    @unittest.skipUnless(HAS,"ONNX")
    def test_runtime(self):
        import onnxruntime as ort,onnx
        p=self.p
        for external in [True,False]:
            folder=p/str(external)
            result=build(dict(self.plan,format="onnx",external=external),folder,source_dir=p)
            j=Project(folder/result["model"],p/("edits"+str(external)))
            layout=folder/"layout.json"
            rev=connect(j,layout,self.links)["revision"]
            self.assertEqual(len(influence(j,layout,rev,self.samples)["new_dependencies"]),2)
            x={("input."+k):np.asarray(v,dtype="f")for k,v in self.samples.items()}
            opts=ort.SessionOptions()
            opts.intra_op_num_threads=1
            a=x["input.a"]
            b=x["input.b"]
            baseA=np.maximum(0,a)+2*np.maximum(0,-a)
            baseB=np.maximum(0,b+[1,0])
            with checkout(j)as path:
                ya,yb=ort.InferenceSession(str(path),opts,providers=["CPUExecutionProvider"]).run(None,x)
                np.testing.assert_array_equal(ya,baseA)
                np.testing.assert_array_equal(yb,baseB)
                graph=onnx.load(path)
                self.assertEqual([n.op_type for n in graph.graph.node].count("Gemm"),2)
            j.bake(rev,p/("ship"+str(external)),weights_only=True)
            target=p/("ship"+str(external))/"model"/result["model"]
            ya,yb=ort.InferenceSession(str(target),opts,providers=["CPUExecutionProvider"]).run(None,x)
            np.testing.assert_array_equal(yb,np.maximum(0,b+[1,0]+a*[3,-1]))
            np.testing.assert_array_equal(ya,baseA+yb@np.array([[1],[-2]]))
            undo(target.parents[1],j.root,p/("back"+str(external)))
            back=open_model(p/("back"+str(external))/"model"/result["model"])
            np.testing.assert_array_equal(back.read("stage.0.weight"),j.read("stage.0.weight"))
    @unittest.skipUnless(HAS,"ONNX")
    def test_convolutions(self):
        import onnxruntime as ort
        p=self.p
        for axes in (1,2,3):
            sources=[]
            for k,t in enumerate(("red","green")):
                np.savez(p/(t+".npz"),conv=np.full((2,1)+(1,)*axes,k+1,dtype="f"),
                         out=np.full((1,2),.5,dtype="f"))
                sources.append(dict(name=t,model=t+".npz",layers=[dict(weight="conv"),dict(weight="out")]))
            folder=p/str(axes)
            spec=dict(streams=sources,layers=[dict(reduce="mean"),{}])
            build(spec,folder,source_dir=p)
            j=Project(folder/"combined.onnx",p/("hist"+str(axes)))
            plan=dict(links=[dict(name="receive",source="green",target="red",stage=0,
                                  value=np.full((1,1)+(1,)*axes,.25),outputs=[1,2])])
            rev=connect(j,folder/"layout.json",plan)["revision"]
            opts=ort.SessionOptions()
            opts.intra_op_num_threads=1
            with checkout(j,rev)as path:
                sess=ort.InferenceSession(str(path),opts,providers=["CPUExecutionProvider"])
                shape=(3,1)+(4,)*axes
                red,green=sess.run(None,{"input.red":np.ones(shape,"f"),"input.green":np.full(shape,4,"f")})
                np.testing.assert_allclose(red,1.5)
                np.testing.assert_allclose(green,8.)
                del sess


@unittest.skipUnless(importlib.util.find_spec("torch"),"Optional PyTorch optimizer")
class Coupled(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=p=Path(temp.name)
        for tag,w in (("a",[[-.25],[.25]]),("b",[[-.5],[.5]])):
            np.savez(p/(tag+".npz"),w=np.array(w,"f"))
        plan=dict(format="npz",layers=[{}],streams=[dict(name=t,model=t+".npz",layers=[dict(weight="w")])
                                                      for t in ("a","b")])
        r=build(plan,p/"stack",source_dir=p)
        self.j=Project(p/"stack"/r["model"],p/"edit")
        self.layout=p/"stack"/"layout.json"
        rng=np.random.default_rng(8)
        for name,count in (("train",128),("held",64)):
            a,b=rng.normal(size=(2,count,1)).astype("f")
            y=((a+b).ravel()>0).astype(int)
            np.savez(p/(name+".npz"),**{"input.a":a,"input.b":b,"target.a":y,"target.b":y})
        from workshop_core.crossfit import dataset
        self.train=dataset(p/"train.npz")
        self.val=dataset(p/"held.npz")
    def test_real_fit(self):
        from workshop_core.weave import audit
        from workshop_core.crossfit import fit,available
        names=[c["name"]for c in available(load(self.layout))]
        self.assertEqual(names,["0.a.to.b","0.b.to.a"])
        plan,result=fit(self.j,self.layout,self.train,self.val,epochs=24,step=.05,batch=64,retain=.1,
                         limit=1.5,loss_cost=1.)
        self.assertTrue(result["positive_on_every_stream"])
        self.assertEqual(len(plan["exclude"]),192)
        rev=connect(self.j,self.layout,plan)["revision"]
        rows=audit(self.j,self.layout,rev)["stages"][0]["cells"]
        for r in rows:
            self.assertEqual(r["active"],2)
            self.assertEqual(r["changed"],0 if r["source"]==r["target"]else 2)
        self.assertEqual(len(influence(self.j,self.layout,rev,self.val["inputs"])["new_dependencies"]),2)
    def test_disjoint(self):
        from workshop_core.crossfit import fit
        with self.assertRaisesRegex(ValueError,"overlap"):
            fit(self.j,self.layout,self.train,self.train)
        with self.assertRaisesRegex(ValueError,"overlap"):
            fit(self.j,self.layout,dict(self.train,sources=["x"]*128),dict(self.val,sources=["x"]*64))
        with self.assertRaisesRegex(ValueError,"connections"):
            fit(self.j,self.layout,self.train,self.val,enabled=["unknown"])
        plan,stats=fit(self.j,self.layout,self.train,self.val,enabled=["0.b.to.a"],epochs=3)
        self.assertEqual(len(plan["links"]),1)
        self.assertFalse(stats["positive_on_every_stream"])
