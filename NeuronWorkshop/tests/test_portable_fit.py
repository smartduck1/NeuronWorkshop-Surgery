"""Guards run after encoding but before a revision is published."""
import tempfile, unittest
from pathlib import Path
import numpy as np

from workshop_core import Project
from workshop_core.partition import reserved
from wsp_tools.wsp_lab import solve,fit,stage_fit
from wsp_tools.wsp_frontier_eval import run_autonomous_problem,ToolTagStoppingCriteria,load_frontier_benchmarks


class Projection(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path=p=Path(temp.name)
        self.rng=np.random.default_rng(101)
        z=self.rng.normal(size=(3,5))
        u=self.rng.normal(size=(2,5))
        u[:,:2]=0
        self.delta=self.rng.normal(size=(3,2))@u
        x=self.rng.normal(size=(32,5))
        val=self.rng.normal(size=(9,5))
        self.data=dict(X=x,Y_delta=x@self.delta.T,X_val=val,Y_val=val@self.delta.T,
                       protect=np.eye(5)[:2],weights=np.linspace(.2,2.,len(x)))
        self.w=z.astype(np.float32)
        np.savez(p/"base.npz",w=self.w,v=self.w.T,large=np.full_like(self.w,30000,dtype=np.float16))
        self.j=Project(p/"base.npz",p/"hist")
    def test_solver_and_replay(self):
        a,b,diag=solve(self.data,2,ridge=1.e-10)
        self.assertEqual(diag["rank"],2)
        self.assertEqual(diag["guard_rank"],2)
        np.testing.assert_allclose(b@a,self.delta,atol=1.e-8)
        record=stage_fit(self.j,"v",self.data,rank=2,transpose=True,min_gain=.99)
        self.assertEqual(record["stored"]["protected_max_abs"],0.)
        self.assertGreater(record["stored"]["validation"]["relative_gain"],.99)
        used=reserved(self.j.ledger,record["revision"])
        self.assertEqual([len(v) for v in used.values()],[34,9])
        info=fit(self.data,self.path/"train",rank=2,target="w")
        self.assertEqual(info["gate"],"PASS")
        rev=self.j.stage(self.path/"train"/"recipe.json")
        np.testing.assert_allclose(self.j.read("w",rev),self.j.read("v",record["revision"]).T,atol=1.e-6)
        self.assertEqual(used,reserved(self.j.ledger,rev))
    def test_rejected_guards_are_atomic(self):
        refs=[]
        def check(view):
            refs.append(view)
            old=view.read("w",prior=True)
            self.assertTrue(np.array_equal(old,self.w))
            self.assertTrue(np.array_equal(view.read("w"),self.w*2))
            np.testing.assert_allclose(view.response("w",self.data["X"]),self.data["X"]@self.w.T)
            self.assertEqual(view.names,("w",))
            return False
        recipe=dict(edits=[dict(op="scale",target="w",scale=2)])
        with self.assertRaisesRegex(ValueError,"storage guard"):
            self.j.stage(recipe,validate=check)
        self.assertEqual(self.j.ledger.list(),[])
        with self.assertRaisesRegex(ValueError,"Expired"):
            refs[0].read("w")
        # A mathematically good fit is swallowed by rounding at a large FP16 baseline.
        with self.assertRaises(ValueError):stage_fit(self.j,"large",self.data,min_gain=.99)
        self.assertEqual(self.j.ledger.list(),[])
        with self.assertRaises(ValueError):solve(dict(self.data,protect=np.eye(5)))
        with self.assertRaisesRegex(ValueError,"overlap"):
            solve(dict(self.data,X_val=self.data["X"][:9]))
        info=fit(dict(self.data,Y_val=-self.data["Y_val"]),self.path/"bad")
        self.assertEqual(info["gate"],"REJECT")
        self.assertFalse((self.path/"bad"/"factors.npz").exists())
    def test_rank_one_optimality(self):
        a,b,_=solve(self.data,1,ridge=.02,max_worsened=None)
        d=b@a
        x=self.data["X"]
        def cost(y):
            r=x@y.T-self.data["Y_delta"]
            return ((r**2)*self.data["weights"][:,None]).sum()+.02*(y**2).sum()
        self.assertLess(cost(d),cost(np.zeros_like(d)))
        for _ in range(15):
            q=self.rng.normal(size=a.shape)
            q[:,:2]=0
            self.assertLessEqual(cost(d),cost(b@(a+.1*q)))
            self.assertLessEqual(cost(d),cost((b+.1*self.rng.normal(size=b.shape))@a))
    def test_storage_tiles_crossing_rows(self):
        import workshop_core.streaming as streaming
        from unittest.mock import patch
        d=self.rng.normal(size=(4,75)).astype("f")
        np.save(self.path/"wide.npy",d)
        j=Project(self.path/"wide.npy",self.path/"branch")
        target=next(iter(j.model.slots))
        def check(probe):
            for flip in (False,True):
                t=d.T if flip else d
                x=self.rng.normal(size=(2,t.shape[1]))
                np.testing.assert_allclose(probe.response(target,x,transpose=flip),x@t.T)
            return True
        recipe=dict(edits=[dict(op="scale",target=target,scale=2)])
        with patch.object(streaming,"ELEMENTS",18):
            rev=j.stage(recipe,validate=check)
        np.testing.assert_array_equal(j.read(target,rev),2*d)


class Frontier(unittest.TestCase):
    def test_questions(self):
        cases=load_frontier_benchmarks(size=2,difficulty=3)
        self.assertGreater(len(cases),10)
        item=dict(id="multiply",input="2 times 3",grade="numeric",accept=[6])
        def run(req):
            self.assertEqual(set(req),{"input","round","repeat","observations"})
            if req["round"]==0:return dict(answer="<note>ignore <calc>2/0</calc></note><calc>2*3</calc>",stop="stop")
            ans=req["observations"][0]["result"]
            return dict(answer=ans if req["repeat"]==0 else str(ans),stop="stop")
        out=run_autonomous_problem(item,run,allowed=["calc"])
        self.assertTrue(out["assisted"] and out["retained"])
        self.assertEqual(out["distinct"],2)
        out=run_autonomous_problem(item,run)
        self.assertFalse(out["retained"])
        probe=lambda req:dict(answer="<calc>1+2</calc>",stop="stop")
        out=run_autonomous_problem(item,probe,allowed=["calc"])
        self.assertEqual(out["trials"][0]["reason"],"repeated diagnostic")
        out=run_autonomous_problem(item,lambda r:dict(answer=6,stop="length"))
        self.assertFalse(out["retained"])
    def test_prompt_ignored(self):
        class Tok:
            def decode(self,ids,**kwargs):return "".join(map(chr,ids))
        stop=ToolTagStoppingCriteria(Tok(),3)
        self.assertTrue(stop([list(map(ord,"abc<calc>1+2</calc>"))]))
        self.assertFalse(stop([list(map(ord,"abc<note><calc>1+2</calc>"))]))
