import importlib.util as util
import unittest
import numpy as np

enabled=all(util.find_spec(x) for x in ("onnx","onnxruntime","scipy"))
if enabled:
    import onnx
    from onnx import helper as h,numpy_helper as nh
    import onnxruntime as ort
    from workshop_lab.acoustic.consensus import choose, route, compile_head
    from workshop_lab.speech.guard import guard
    from workshop_lab.speech.stabilize import stabilize
    from workshop_core.graph import ensemble

    def head(w,labels=None,opset=18):
        def array(n,shape):return h.make_tensor_value_info(n,1,shape)
        g=h.make_graph([
            h.make_node("MatMul",["frame","trunk"],["shared"]),
            h.make_node("Relu",["shared"],["h"]),
            h.make_node("MatMul",["h","weight"],["z"]),
            h.make_node("Softmax",["z"],["probability"],axis=1),
        ],"example",[array("frame",[None,4])],[array("probability",[None,3])],
            [nh.from_array(np.eye(4,dtype="f"),"trunk"),nh.from_array(np.asarray(w,"f"),"weight")])
        m=h.make_model(g,opset_imports=[h.make_opsetid("",opset)],ir_version=9)
        if labels:h.set_model_props(m,{"classes":labels})
        onnx.checker.check_model(m,full_check=True)
        return m.SerializeToString()

    def run(raw,x,**other):
        opt=ort.SessionOptions()
        opt.intra_op_num_threads=opt.inter_op_num_threads=1
        return ort.InferenceSession(raw,opt,providers=["CPUExecutionProvider"]).run(
            None,{"frame":np.asarray(x,"f"),**other})[0]


@unittest.skipUnless(enabled,"ONNX lab dependencies not installed")
class Graph(unittest.TestCase):
    def setUp(self):
        self.x=np.eye(4)
        self.a=[[1,0,.9],[0,5,.1],[0,1,1],[.1,0,4]]
        self.b=[[0,.1,5],[1,0,2],[1,2,3],[3,2,1]]
        self.c=[[0,.1,6],[1,0,2],[3,1,1],[1,2,3]]

    def test_ensemble_matches_calibration_and_unseen(self):
        for version in (13,18):
            nets={k:head(v,opset=version)for k,v in zip(["start","move","vote"],[self.a,self.b,self.c])}
            train={k:run(m,self.x)for k,m in nets.items()}
            picks,_=choose([2,1,1,2],train,base="start",leaders=["move"],reviewers=["vote"],allowed=[0,2])
            self.assertEqual(picks[0]["config"]["fixed"],1)
            cfg=dict(picks[0]["config"],peers=["vote"])
            raw=compile_head(nets["start"],nets,cfg)
            # The equal trunk is used only once.
            self.assertEqual(sum(n.op_type=="Relu"for n in onnx.load_model_from_string(raw).graph.node),1)
            for x in [self.x,np.random.default_rng(8).normal(size=(75,4)),self.x[:1]]:
                out=run(raw,x)
                scores={k:run(m,x)for k,m in nets.items()}
                np.testing.assert_array_equal(route(scores,cfg),out.argmax(1))
                np.testing.assert_allclose(np.sort(scores["start"]),np.sort(out),atol=1e-6)
            np.testing.assert_array_equal(run(raw,self.x).argmax(1),[2,1,1,2])

    def test_groups_irregular(self):
        main,trial=head(self.a),head(self.b)
        compiled=guard(main,trial,allowed=[2,0])
        p=run(main,self.x)
        after=run(compiled,self.x)
        np.testing.assert_array_equal(after[:,1],p[:,1])
        np.testing.assert_array_equal(after.argmax(1),[2,1,1,0])
        self.assertTrue(np.array_equal(after[1:3],p[1:3]))
        with self.assertRaises(ValueError):
            guard(main,trial,allowed=[0,0])
        with self.assertRaisesRegex(ValueError,"order"):
            guard(head(self.a,"abc"),head(self.b,"bac"),allowed=[0,2])
        with self.assertRaises(ValueError):
            ensemble(main,dict(b=trial),dict(leader="b",peers=["b"],allowed=[0,1],cap=.9,floor=.1))

    def test_calibration_batch_axis(self):
        model=head(self.a)
        t=stabilize(model,1.5)
        np.testing.assert_allclose(run(model,self.x).argmax(1),run(t,self.x).argmax(1))
        m=onnx.load_model_from_string(model)
        m.graph.input.append(h.make_tensor_value_info("len",7,[None]))
        raw=stabilize(m.SerializeToString(),1.,frames="frame",lengths="len",time_axis=1)
        y=run(raw,self.x,len=np.array([1,0,4,5],np.int64))
        np.testing.assert_allclose(y[[1,3]],1/3,atol=1e-6)
        np.testing.assert_array_equal(y[[0,2]],run(model,self.x)[[0,2]])

    def test_changed_feature_is_not_shared(self):
        base=head(self.a)
        m=onnx.load_model_from_string(head(self.b))
        m.graph.initializer[0].CopyFrom(nh.from_array(-np.eye(4,dtype="f"),"trunk"))
        to=guard(base,m.SerializeToString(),allowed=[0,2])
        self.assertEqual(sum(n.op_type=="Relu"for n in onnx.load_model_from_string(to).graph.node),2)
