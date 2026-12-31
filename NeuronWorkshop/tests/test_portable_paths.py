import tempfile
from pathlib import Path
import unittest

import numpy as np

from workshop_core import Project,open_model
from workshop_core.common import WorkshopError
from workshop_core.paths import Link,Point,SignalGraph


class Arrays(unittest.TestCase):
    def setUp(self):
        self.x=np.arange(8,dtype="f4").reshape(4,2)
        self.a=np.array([[2,0],[0,1]],dtype="f4")
        self.b=np.array([[-2,1],[0,-3]],dtype="f4")
        self.state=dict(w=self.a)
        op=lambda state,x:x@state["w"].T
        g=SignalGraph().add("prep",["input"],lambda x:x/2)
        g.add("east",["prep"],op,state=self.state)
        g.add("west",["input"],op,state=dict(w=self.b))
        g.add("output",["east","west"],np.add)
        self.session=g.capture(dict(input=self.x))
        self.change=Point("east","w",(0,0),2)

    def test_branch(self):
        inp=self.x.copy()
        self.x*=5
        s=self.session
        s.baseline("west")[0]*=7
        y=s.replay([self.change],verify=True)
        self.assertEqual(y.visited,("east","output"))
        self.assertEqual(set(y.reused),{"prep","west"})
        self.assertEqual(y.drift["output"]["changed"],3)
        self.assertEqual(y.drift["output"]["peak_index"],[3,0])
        np.testing.assert_array_equal(y.result("output"),inp/2@np.diag([4,1])+inp@self.b.T)
        y.values["west"]*=8
        np.testing.assert_array_equal(s.baseline("west"),inp@self.b.T)
        self.a[0,0]=7
        with self.assertRaises(WorkshopError):
            s.replay([self.change])

    def test_link_and_ablation(self):
        s=self.session
        v=s.replay(links=[Link("west","east",np.eye(2,dtype="f4"),.5)],verify=True)
        self.assertEqual(v.visited,("east","output"))
        np.testing.assert_array_equal(v.values["output"],s.baseline("output")+.5*s.baseline("west"))
        u=s.replay(inject={"east":lambda x:x-x},verify=True)
        np.testing.assert_array_equal(u.values["output"],s.baseline("west"))
        t=s.replay(inject={"input":self.x*2},verify=True)
        self.assertEqual(len(t.visited),4)
        self.assertEqual(s.replay().visited,())
        for link in [Link("output","prep"), Link("unknown","prep"),
                     Link("west","east",np.ones((1,2),"f4"))]:
            with self.assertRaises(WorkshopError):
                s.replay(links=[link])
        with self.assertRaises(WorkshopError):
            s.replay(inject={"east":self.x.ravel()})

    def test_reject_stale_hidden_state(self):
        secret=[1]
        g=SignalGraph().add("prefix",["i"],lambda x:x+secret[0])
        g.add("tail",["prefix"],lambda x:x/4)
        s=g.capture(dict(i=self.x))
        secret[0]+=2
        with self.assertRaisesRegex(WorkshopError,"Replay mismatch"):
            s.replay(inject={"tail":lambda x:x+1},verify=True)

    def test_positions_and_session_export(self):
        for p in [Point("east","w",(0,),1),Point("east","w",(0,0),1e-15),
                  Point("east","w",(2,0),1),Point("west","b",(1,0),1)]:
            with self.assertRaises(WorkshopError):
                self.session.replay([p])
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/"unknown-layer-setup.npz"
            np.savez(f,pose=self.a)
            q=Project(f,Path(d)/"history")
            args=(q,[self.change],{("east","w"):"pose"})
            rev=self.session.stage(*args)
            self.assertEqual(q.read("pose",rev)[0,0],4)
            np.testing.assert_array_equal(open_model(f).read("pose"),self.a)
            with self.assertRaisesRegex(WorkshopError,"Checkpoint weight differs"):
                self.session.stage(*args,parent=rev)

    def test_repeated_parameter(self):
        weight=np.array([[2.0]])
        op=lambda p,x:x@p["w"]
        g=SignalGraph().add("t0",["x"],op,state=dict(w=weight))
        g.add("t1",["t0"],op,state=dict(w=weight))
        s=g.capture(dict(x=np.ones((1,1))))
        x=Point("t1","w",(0,0),1)
        t=s.replay([x],verify=True)
        self.assertEqual(t.result("t1").item(),9)
        self.assertEqual(t.visited,("t0","t1"))
        with self.assertRaisesRegex(WorkshopError,"shared"):
            s.replay([x,Point("t0","w",(0,0),2)])


try:
    import torch
except ImportError:
    torch=None


@unittest.skipUnless(torch,"Optional torch tests")
class Reverse(unittest.TestCase):
    def test_native_shared_projection(self):
        torch.manual_seed(15)
        net=torch.nn.Linear(3,3,bias=False).double().eval()
        with torch.no_grad():
            net.weight.copy_(torch.eye(3,dtype=torch.float64))
        g=SignalGraph().add("t0",["x"],net).add("t1",["t0"],net)
        x=torch.tensor([[2.,-1.,1.],[1.,7.,3.]],dtype=torch.float64)
        s=g.capture(dict(x=x),strict=True)
        choices={"twice":[Point("t1","weight",(0,0),.5)],
                 "cancel":[Point("t0","weight",(0,0),-.5)],
                 "two":[Point("t1","weight",(1,1),.3), Point("t0","weight",(0,2),.5)]}
        report=s.rank(choices,lambda vals:vals["t1"][:,0], verify_top=3)
        self.assertEqual(report["reverse_passes"],2)
        self.assertEqual([v["name"] for v in report["ranking"]],["two","twice","cancel"])
        self.assertEqual(report["ranking"][0]["predicted"],[1.,3.])
        self.assertEqual(report["ranking"][0]["measured"],[1.,3.])
        best=report["ranking"][1]
        self.assertEqual(best["name"],"twice")
        self.assertEqual(best["predicted"],[2.,1.])
        self.assertEqual(best["measured"],[2.5,1.25])
        self.assertAlmostEqual(best["max_error"],.5)
        self.assertIsNone(net.weight.grad)
        torch.testing.assert_close(net.weight,torch.eye(3,dtype=torch.float64))
        net.train()
        with self.assertRaisesRegex(WorkshopError,"eval"):
            s.replay()

    def test_batched_derivatives(self):
        torch.manual_seed(271)
        net=torch.nn.Linear(64,32,bias=False).double().eval()
        g=SignalGraph.sequential([net])
        x=torch.randn(7,64,dtype=torch.float64)
        session=g.capture(dict(input=x))
        choices={str(i):[Point("0","weight",(i//64,i%64),.0625)] for i in range(2048)}
        out=session.rank(choices,lambda y:y["0"].sum(),verify_top=4)
        self.assertEqual(out["reverse_passes"],1)
        expected=x.sum(0)*.0625
        for row in out["ranking"]:
            self.assertAlmostEqual(row["mean"],float(expected[int(row["name"])%64]),places=12)
        self.assertTrue(all(row["max_error"]<1.e-12 for row in out["ranking"][:4]))

    def test_native_and_staged_model_match(self):
        import copy
        torch.manual_seed(51)
        model=torch.nn.Sequential(torch.nn.Linear(6,9),torch.nn.SiLU(),torch.nn.Linear(9,5)).eval()
        x=torch.randn(14,6)
        session=SignalGraph.sequential(model).capture({"input":x})
        torch.testing.assert_close(session.baseline("2"),model(x))
        p=Point("2","weight",(1,8),.125)
        row=session.rank({"a":[p]},lambda y:y["2"][:,1].sum(),verify_top=1)["ranking"][0]
        self.assertLess(row["max_error"],1e-5)
        self.assertEqual(row["recomputed"],["2"])
        self.assertEqual(len(row["reused"]),2)
        with tempfile.TemporaryDirectory()as d:
            pth=Path(d)/"f.npz"
            np.savez(pth,**{n:w.detach().numpy()for n,w in model.named_parameters()})
            j=Project(pth,Path(d)/"journal")
            rev=session.stage(j,[p],{("2","weight"):"2.weight"})
            j.bake(rev,Path(d)/"baked",weights_only=True)
            new=copy.deepcopy(model)
            with np.load(Path(d)/"baked/model/f.npz")as file:
                new.load_state_dict({k:torch.from_numpy(file[k])for k in file.files})
            torch.testing.assert_close(new(x),session.replay([p]).result("2"),rtol=0,atol=0)
        with torch.no_grad():
            model[0].weight[0,1]+=3
        with self.assertRaisesRegex(WorkshopError,"Registered state"):
            session.replay([p])
