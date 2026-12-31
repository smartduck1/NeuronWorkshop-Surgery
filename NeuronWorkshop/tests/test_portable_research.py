"""Exercise independent earlier algorithms on new dimensions and examples."""
import unittest
import numpy as np
import importlib.util as util
import io
full=all(util.find_spec(k)for k in ("torch","scipy","safetensors","onnx","onnxruntime","rapidfuzz"))


class Research(unittest.TestCase):
    def test_ranking_and_recheck(self):
        from workshop_lab.recovery.search import rank,propose
        from workshop_lab.recovery.counterexample import choose,score
        from workshop_lab.recovery.scan import inspect,design
        from workshop_lab.recovery.frontier import interactions,frontier
        from workshop_lab.recovery.coda import mask,parts,build
        from workshop_lab.chain.follow import lattice,minimal_sets
        rng=np.random.default_rng(88)
        for n in [3,7,44]:
            def name(prefix):return prefix.ljust(n,"0")
            d={name(s):dict(r=int(s!="10"),g=int(s in ("10","11")),q=int(s=="11"))
                    for s in ["00","01","10","11"]}
            goals={"primary":["g","q"]}
            self.assertEqual(rank(d,**goals)[0]["name"],name("11"))
            witness=choose(d,**goals)
            self.assertTrue(witness["complete"])
            self.assertEqual(score(witness,d[name("11")])["failed"],[])
            alt={k:dict(v) for k,v in d.items()}
            alt[name("01")]["g"]=1
            self.assertFalse(inspect(d,alt)["stable"])
            self.assertTrue(frontier(d))
            study=interactions(d,name("00"))
            self.assertEqual(len(study["pairs"]),1)
            self.assertEqual(study["pairs"][0]["cases"],{"r":1,"q":1})
            proposed=propose(d,3,budget=20,**goals)
            self.assertFalse(set(r["name"]for r in proposed)&set(d))
            self.assertEqual(proposed,propose(d,3,budget=20,**goals))
            self.assertTrue(design(d,count=2))
            self.assertEqual(set(lattice(name("11"))),d.keys())
            self.assertEqual(minimal_sets([name("01"),name("11")]),[[1]])
            groups={str(i):[dict(target="layer",op="add",value=float(rng.normal()))]for i in range(n)}
            bits=mask(["0","1"],groups)
            self.assertEqual(parts(bits,groups),["0","1"])
            self.assertEqual(len(build(bits,groups)["edits"]),2)
        with self.assertRaises(ValueError):rank({"00":{"a":0},"11":{"b":0}})
        with self.assertRaises(ValueError):propose({"10":{"a":1}})

    def test_wire_roundtrip(self):
        from workshop_lab.storage.wire import encode,decode
        for blob in [b"x",bytes(range(253))*300,bytes(range(98)),b"\x00"*41869]:
            packed=encode(blob)
            self.assertEqual(decode(io.BytesIO(packed),len(blob)),blob)
            broken=bytearray(packed)
            broken[14]^=1
            with self.assertRaises(ValueError):decode(io.BytesIO(broken),len(blob))

    def test_geometry_unequal_ranks(self):
        from workshop_lab.evidence.geometry import measure
        rng=np.random.default_rng(941)
        a=rng.normal(size=(2,13))
        b=rng.normal(size=(5,2))
        c=rng.normal(size=(3,13))
        d=rng.normal(size=(5,3))
        report=measure(dict(key=a,value=b),dict(key=c,value=d),
            links={"key":"value"},scales={"key":(1.25,.5)})
        record=report["changed"][0]
        self.assertAlmostEqual(record["delta"],np.linalg.norm(b@a*1.25-d@c*.5))
        self.assertEqual(report["totals"]["adapters"]["changed"],1)

    def test_three_pass_order_noise(self):
        from workshop_lab.evidence.verdict import analyse,gate
        rows=[dict(id=f"q{k}",split="fresh",domain="math",group=k)for k in range(10)]
        def tests():
            return {arm+j:{c["id"]:dict(ok=int(arm=="3"),status="correct"if arm=="3"else"wrong",answer=arm)
                    for c in rows}for arm in "03" for j in "abc"}
        results=analyse(rows,tests())
        plan=dict(families=["x"],min_groups=10,min_gain=.2,alpha=.05,block_stable_losses=True,
                  block_anchor_losses=True)
        self.assertFalse(gate(dict(x=results),plan)["x"]["blockers"])
        broken=tests()
        for k in broken["3b"]:broken["3b"][k]["ok"]=0
        noisy=analyse(rows,broken)
        self.assertTrue(gate(dict(x=noisy),plan)["x"]["blockers"])
        self.assertEqual(len(noisy["drift"]["3"]["reversed_only"]),10)

    def test_factor_projection_uses_measured_width(self):
        from workshop_lab.live.ink_selective import match_b
        a=np.eye(5,9)
        b=np.zeros((7,5))
        desired=np.ones((7,5))
        x=np.eye(9)
        w,metrics=match_b(b,desired,a,[(x[:2],1.)],[(x[2:4],1.)])
        self.assertGreater(w[0,0],.95)
        np.testing.assert_array_equal(w[:,2:],0)
        self.assertLess(metrics["leak"],1e-6)

    @unittest.skipUnless(full,"lab dependencies not installed")
    def test_density_cuts_and_interactions(self):
        from workshop_lab.vision.interactions import exact
        from workshop_lab.vision.guardedit import sweep
        from workshop_lab.vision.density import sample_metrics
        from workshop_lab.chain.page_trace import route
        from workshop_lab.vision.readercheck import grade
        data=np.array([[1.,1.],[1.,0.],[1.,1.],[0.,0.]])
        main,pair=exact(data)
        np.testing.assert_allclose(main.sum(0),[1.,1.])
        np.testing.assert_allclose(pair[1,0],[1.,0.])
        score=np.array([[1.,0.],[1.,0.],[0.,2.]])
        slopes=np.array([[-2.,0.],[-1.05,.2],[0.,0.]])
        labels=np.array([1,0,1])
        found=sweep(score,slopes,labels)
        self.assertEqual(found["fixed"],1)
        self.assertEqual(found["lost"],0)
        self.assertTrue(.5<found["scale"]<.8)
        f=np.array([[0.,1.,0.],[0.,0.,0.]])
        m=sample_metrics(f,f.size,0)
        self.assertEqual(m["dead_channels"],1)
        self.assertAlmostEqual(m["density"],1/6)
        votes=route(np.eye(3)[None,:,:]*15,np.ones((1,3))*4,mapping=[0,1,2])
        np.testing.assert_array_equal(votes,[[0,1,2]])
        r=grade(np.array([0,1,2]),np.array([2,1,2]),votes[0],targets=[0,1,2])
        self.assertEqual(r["both_chose_fixed"],1)

    @unittest.skipUnless(full,"lab dependencies not installed")
    def test_small_acoustic_teacher(self):
        import torch
        from workshop_lab.frontier import voice
        from workshop_lab.frontier.pack import quantize,restore
        from workshop_lab.speech.design import matrix_fit,solve
        from workshop_lab.sweep.lenses import fit,predict
        from workshop_lab.speech.branch import diagnostics
        torch.manual_seed(32)
        w={voice.W1:torch.randn(5,10),voice.B1:torch.randn(5),
           voice.W2:torch.randn(4,5),voice.B2:torch.randn(4),"mu":torch.zeros(10),"sd":torch.ones(10)}
        x=torch.randn(16,2,10)
        y=torch.arange(16)%4
        gram,rhs,n,_=voice.calibration([(x,y,None)],w)
        self.assertEqual((tuple(gram.shape),tuple(rhs.shape),n),((11,11),(11,8),16))
        code=voice.readout(gram,rhs,.2,.1)
        out=voice.predict(x,code)
        self.assertEqual(tuple(out.shape),(16,2,4))
        ids,costs=voice.policy(out.softmax(-1),[1.1],costs=[4,16])
        self.assertTrue(torch.equal(ids,out[:,1].argmax(1)))
        self.assertEqual(costs.sum(),256)
        diag=diagnostics(y,out[:,0],out[:,1],protected=[1,3])
        self.assertEqual(diag["net"],diag["fixed"]-diag["lost"])
        fit_lenses=fit(x[:,0].numpy(),y.numpy(),split=3)
        self.assertEqual(predict(fit_lenses,x[:,1].numpy())[2].shape,(16,4))
        for mode in ["lda","ridge"]:
            mat,bias=solve(matrix_fit(x[:,0],y,4,torch.ones(16)),mode,.5)
            self.assertEqual(tuple(mat.shape),(4,10))
        a=torch.randn(5,64)
        for bits in (4,8):
            b=restore(*quantize(a,bits))
            self.assertLess(float((b-a).abs().max()),float(a.abs().max())/(2**bits-2)+1e-6)

    @unittest.skipUnless(full,"lab dependencies not installed")
    def test_nonstandard_tdt_interface(self):
        from workshop_lab.speech.tdt import Decoder,offsets
        class Rec:
            def run(self,_,data):
                h,c=data["h"],data["c"]
                assert h.shape==c.shape==(1,1,5)
                return data["token"],None,h,c
        class Pair:
            def run(self,_,data):
                i=int(data["x"].item())
                z=np.array([-2.,-2.,-2.,-1.,3.],np.float32)
                z[i]=4.
                return [z]
        d=Decoder(Rec(),Pair(),["x","y","<blk>"],state_shape=(1,1,5),durations=(0,1),
             names={"token":"token","length":"n","hidden":"h","cell":"c","encoder":"x","decoder":"z"})
        predictions,cache,states=d.evaluate(np.array([[0],[0],[1],[2]]),[(0.,0.,0.),(8.,0.,0.)])
        self.assertEqual(predictions,["xxy",""])
        self.assertEqual(len(offsets(d.tokens,[0,0,0],durations=2)),5)
        self.assertLess(cache,8)

    @unittest.skipUnless(full,"lab dependencies not installed")
    def test_optimization_compares_all_rivals(self):
        import torch
        from workshop_lab.frontier.constraints import optimize
        x=torch.eye(4)
        base=torch.zeros(4,8)
        y=torch.tensor([3,1,6,-1])
        w,_,ok=optimize(x,base,y,1.,10.)
        self.assertTrue(ok)
        self.assertEqual(tuple(w.shape),(7,4))
        self.assertTrue(torch.equal((x@w.T)[:3].argmax(1),y[:3]))
        self.assertEqual(w[:,3].abs().sum(),0.)
