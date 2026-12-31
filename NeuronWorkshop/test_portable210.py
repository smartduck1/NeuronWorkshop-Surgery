"""Use unrelated, generated local models. No pretrained checkpoint, cache or account."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from workshop_core import Project, open_model
from experiments import experiment, MODES

class OwnModel(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d=Path(self.tmp.name)
        self.base=self.d/"external model.npz"
        self.data=dict(head=np.array([[1,0],[0,1]],"f"),up=np.eye(2,dtype="f"),bias=np.zeros(2,"f"))
        np.savez(self.base,**self.data)
        self.orig=self.base.read_bytes()
        self.p=Project(self.base,self.d/"own history")
        self.plan=dict(target="head",panel=[
            dict(id="a",input=[1.,0.],accept=[0],belief=[.9,.1]),
            dict(id="b",input=[0.,1.],accept=[1],belief=[.1,.9]),
            dict(id="c",input=[1.,.90],accept=[1],belief=[.1,.9])])
        self.ed=[dict(row=1,column=0,delta=.3)]
    def run_lab(self,mode,receipt=None,**kw):
        return experiment(self.p,"base",dict(self.plan,mode=mode,**kw),self.d,receipt=receipt)
    def tearDown(self):
        self.assertEqual(self.orig,self.base.read_bytes())
    def test_stage_and_export(self):
        result=self.run_lab("edit",edits=self.ed)
        self.assertEqual(result["evaluation"]["gains"],1)
        self.assertEqual(result["evaluation"]["losses"],0)
        rev=self.run_lab("edit",result["receipt"],edits=self.ed)["revision"]
        out=self.d/"baked"
        with self.assertRaises(ValueError):self.p.bake(rev,out)
        self.p.bake(rev,out,weights_only=True)
        self.assertAlmostEqual(float(self.p.read("head",rev)[1,0]),.3)
        self.assertEqual(self.p.read("head")[1,0],0)
        self.assertTrue(any(p.name.endswith(".npz")for p in out.rglob("*")))
        r=experiment(self.p,rev,dict(self.plan,mode="compare"),self.d)
        self.assertEqual(r["evaluation"]["gains"],1)
    def test_wrong_dimensions_nan(self):
        for row in ([1],[1,float("nan")],[True,1]):
            self.plan["panel"][0]["input"]=row
            with self.assertRaises(ValueError):self.run_lab("edit",edits=self.ed)
    def test_refuse_regression(self):
        r=self.run_lab("edit",edits=[dict(row=1,column=0,delta=2)])
        self.assertTrue(r["evaluation"]["losses"])
        with self.assertRaises(ValueError):
            self.run_lab("edit",r["receipt"],edits=[dict(row=1,column=0,delta=2)])
        self.assertFalse(list((self.p.root/"revisions").iterdir()))
    def test_receipt_binding(self):
        result=self.run_lab("edit",edits=self.ed)
        self.plan["panel"][0]["accept"]=[0,1]
        with self.assertRaises(ValueError):
            self.run_lab("edit",result["receipt"],edits=self.ed)
    def test_unknown_and_equivalent(self):
        self.plan["panel"][0]["accept"]=[0,1]
        self.plan["panel"][1].pop("accept")
        r=self.run_lab("edit",edits=[dict(row=1,column=0,delta=2)])
        self.assertEqual(r["evaluation"]["losses"],0)
        self.assertTrue(r["reasons"])
    def test_joint(self):
        for act in ("gelu","silu","relu"):
            r=self.run_lab("cascade",activation=act,input_layer="up",bias="bias",
                           edits=[dict(row=1,column=0,delta=.07,layer="in"),dict(row=1,column=0,delta=.07)])
            self.assertLess(r["cached_max_error"],1e-9)
            self.assertEqual(r["cache_vote_mismatches"],0)
        self.assertEqual(r["interaction_only"],["c"])
        self.assertTrue(r["evaluation"]["cases"][0]["contributions"])
        self.assertEqual(self.run_lab("split",input_layer="up")["max_score_change"],0.)
    def test_portfolio(self):
        r=self.run_lab("portfolio",edits=self.ed)
        self.assertEqual(r["estimated_combinations"][0]["mask"],1)
        self.assertEqual(len(r["estimated_combinations"]),2)
    def test_stream(self):
        for cache in [0,1]:
            r=self.run_lab("stream",cache=cache)
            self.assertLess(r["max_score_change"],1e-6)
            self.assertEqual(r["stream"]["calls"],3)
    def test_mixed(self):
        for bits in (4,125):
            r=self.run_lab("precision",bits=bits)
            self.assertEqual(r["shape"],[2,2])
    def test_feedback(self):
        rows=[dict(id="liked",input=[1.1,0.],previous=[0.,0.],vote=1,chosen=1)]
        r=self.run_lab("feedback",practice=rows)
        self.assertEqual(r["evaluation"]["gains"],0)
        self.assertTrue(r["reasons"])
        self.assertAlmostEqual(r["max_score_change"],.02)
        self.plan["panel"].append(dict(id="near",input=[1.,.99],accept=[1]))
        r=self.run_lab("feedback",practice=rows)
        self.assertEqual(r["evaluation"]["gains"],1)
        rows[0]["vote"]=0
        self.assertEqual(self.run_lab("feedback",practice=rows)["changed_coefficients"],0)
    def test_repair_and_teacher(self):
        with self.assertRaises(ValueError):
            self.run_lab("repair",practice=[dict(id="duplicate",input=[1.,.90],accept=[1])])
        for mode in ["repair","distill"]:
            r=self.run_lab(mode,practice=[dict(id="new",input=[1.,.89],accept=[1],teacher=[0.,3.])],steps=1)
            self.assertEqual(r["evaluation"]["gains"],1)
    def test_graft(self):
        np.savez(self.d/"other.npz",decoder=np.array([[1,0],[.31,1.]],"f"))
        r=self.run_lab("graft",donor="other.npz",donor_tensor="decoder")
        self.assertEqual(r["evaluation"]["gains"],1)
        with self.assertRaises(ValueError):
            self.run_lab("graft",donor="../other.npz",donor_tensor="decoder")
    def test_own_safetensors(self):
        from safetensors.numpy import save_file
        f=self.d/"outside.safetensors"
        save_file({"decoder":self.data["head"].astype("f2")},str(f))
        self.p=Project(f,self.d/"second history")
        self.plan["target"]="decoder"
        r=self.run_lab("edit",edits=self.ed)
        self.assertGreater(r["rounding_max"],0)
        rev=self.run_lab("edit",r["receipt"],edits=self.ed)["revision"]
        self.assertEqual(self.p.read("decoder",rev)[1,0],np.float16(.3))
        self.assertEqual(self.run_lab("inspect")["density"],.5)
    def test_transpose(self):
        r=self.run_lab("edit",transpose=True,edits=self.ed)
        rev=self.run_lab("edit",r["receipt"],transpose=True,edits=self.ed)["revision"]
        self.assertAlmostEqual(float(self.p.read("head",rev)[0,1]),.3)
    def test_panel_file(self):
        p=self.d/"grade.json"
        p.write_text(json.dumps({"cases":self.plan["panel"]}))
        self.plan["panel"]=p.name
        r=self.run_lab("edit",edits=self.ed)
        self.assertEqual(r["evaluation"]["n"],3)

    def test_local_causal_model(self):
        from transformers import GPT2Config,GPT2LMHeadModel
        from capture210 import main
        folder=self.d/"tiny model"
        m=GPT2LMHeadModel(GPT2Config(vocab_size=29,n_embd=12,n_head=2,n_layer=1,n_positions=12,
                                   tie_word_embeddings=False,bos_token_id=1,eos_token_id=2))
        m.save_pretrained(folder)
        prompts=self.d/"rows.json"
        prompts.write_text(json.dumps(dict(cases=[dict(id="local",ids=[1,8,9])])))
        out=self.d/"captured.json"
        main([str(folder),str(prompts),str(out)])
        panel=json.loads(out.read_bytes())
        self.assertEqual(len(panel["cases"][0]["input"]),12)
        model=Project(folder,self.d/"gpt-history")
        plan=dict(mode="edit",target="lm_head.weight",panel=panel,edits=[dict(row=1,column=1,delta=.01)])
        result=experiment(model,"base",plan,self.d)
        self.assertEqual(result["evaluation"]["graded"],0)
        self.assertTrue(result["reasons"])
    def test_onnx_tensors(self):
        import onnx
        from onnx import helper as h,TensorProto as tp
        src=self.d/"user.onnx"
        graph=h.make_graph([h.make_node("MatMul",["X","M"],["Y"])],"user",
            [h.make_tensor_value_info("X",tp.FLOAT,[None,2])],[h.make_tensor_value_info("Y",tp.FLOAT,[None,2])],
            [onnx.numpy_helper.from_array(self.data["head"],"M")])
        graph=h.make_model(graph,opset_imports=[h.make_opsetid("",17)],ir_version=9)
        onnx.save(graph,src)
        self.p=Project(src,self.d/"onnx-history")
        self.plan["target"]="M"
        r=self.run_lab("edit",transpose=True,edits=self.ed)
        rev=self.run_lab("edit",r["receipt"],transpose=True,edits=self.ed)["revision"]
        baked=self.d/"onnx-baked"
        self.p.bake(rev,baked,weights_only=True)
        import onnxruntime as ort
        session=ort.InferenceSession(str(next(baked.rglob("*.onnx"))),providers=["CPUExecutionProvider"])
        predict=session.run(None,{"X":np.array([c["input"]for c in self.plan["panel"]],"f")})[0]
        self.assertEqual(predict.argmax(1).tolist(),[0,1,1])

if __name__=="__main__":
    unittest.main(verbosity=2)

