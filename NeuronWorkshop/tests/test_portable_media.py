"""Portable image, waveform and array replay with source-family isolation."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest,importlib.util
import numpy as np

from workshop_core import Project,evaluate
from workshop_core.common import WorkshopError,hashfile
from workshop_core.runners import runner_from_config
from workshop_core.media import Assets,pin_panel,ctc
from workshop_core.partition import clusters,from_panel
from workshop_core.evaluation import panel_spec,replay_check
from workshop_core.campaign import Campaign


def has(*modules):
    return all(importlib.util.find_spec(m)is not None for m in modules)


class Media(unittest.TestCase):
    def setUp(self):
        t=TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root=Path(t.name)

    def test_array_reuse_and_renaming(self):
        d=self.root
        np.save(d/"v.npy",np.array([1.,0.]))
        np.save(d/"other.npy",np.array([1.,0.]))
        panel=dict(cases=[dict(id="z",input=dict(asset="v.npy"),accept=[0])])
        prompt=pin_panel(d,panel)["cases"][0]["input"]
        cache=Assets(d,"array",{},max_bytes=200)
        data=cache.read(prompt)
        data[0]=7
        self.assertEqual(cache.read(prompt)[0],1.)
        self.assertEqual(cache.hits,1)
        panel["cases"].append(dict(id="x",input=dict(asset="other.npy"),accept=[0]))
        with self.assertRaises(WorkshopError):pin_panel(d,panel)
        with self.assertRaises(WorkshopError):cache.read(dict(prompt,asset="../v.npy"))
        np.save(d/"v.npy",np.array([0.,1.]))
        with self.assertRaisesRegex(WorkshopError,"changed"):cache.read(prompt)

    def test_training_and_campaign_family_protection(self):
        d=self.root
        np.savez(d/"base.npz",w=np.array([[1,0],[0,1]],np.float32))
        project=Project(d/"base.npz",d/"history")
        runtime=runner_from_config(dict(type="dense",layers=[dict(weight="w")]))
        prior=dict(split="train",cases=[dict(id="t",input=[10,1],accept=[1],families=["writer 11"])])
        edit=dict(op="add",target="w",slice=[1,0],value=4.)
        rev=project.stage(dict(edits=[edit],**from_panel(prior)))
        test=dict(split="test",cases=[dict(id="a",input=[1,0],accept=[1],families=["Writer  11"])])
        with self.assertRaisesRegex(WorkshopError,"overlaps"):evaluate(project,rev,test,runtime)
        test["cases"][0]["families"]=["speaker 1"]
        test["cases"].append(dict(id="b",input=[2,0],accept=[1],families=["speaker 1","session B"]))
        test["cases"].append(dict(id="c",input=[3,0],accept=[1],families=["session B"]))
        self.assertEqual(len(clusters(test)),1)
        score=evaluate(project,rev,dict(test,min_sources=2),runtime)["summary"]
        self.assertFalse(score["eligible"])
        self.assertEqual(score["sources"]["with_gain"],1)
        self.assertEqual(len(score["gains"]),3)
        study=Campaign(project,d/"study",dict(groups=[dict(name="g",edits=[edit])]),
                       dict(test,split="validation"),runtime)
        study.run(1)
        study.freeze()
        test["cases"]= [dict(id="e",input=[20,0],accept=[1],families=["SESSION b"])]
        with self.assertRaisesRegex(WorkshopError,"overlapping"):study.confirm(test)
        self.assertFalse((study.folder/"test-pin").exists())

    @unittest.skipUnless(has("PIL"),"Pillow")
    def test_picture_to_classification_with_crop(self):
        from PIL import Image
        d=self.root
        Image.fromarray(np.array([[255,0,0],[0,0,0]],np.uint8)).save(d/"photo.png")
        base=d/"image.npz"
        np.savez(base,w=np.array([[0,1],[1,0]],np.float32))
        config=dict(type="media",kind="image",settings=dict(mode="L",layout="flat"),
                runtime=dict(type="dense",layers=[dict(weight="w")],trace=True))
        project=Project(base,d/"changes")
        trial=project.stage(dict(edits=[dict(target="w",op="set",value=[[1,0],[0,1]])]))
        runner=runner_from_config(config,assets=d)
        panel=pin_panel(d,dict(batches=[1,2],split="test",cases=[
            dict(id="left",input=dict(asset="photo.png",view=dict(crop=[0,0,2,1])),accept=[0]),
            dict(id="right",input=dict(asset="photo.png",view=dict(crop=[0,0,2,1],flip="horizontal")),accept=[1])]))
        report=evaluate(project,trial,panel,runner)
        self.assertEqual(report["summary"]["sources"]["groups"],1)
        self.assertEqual(len(report["summary"]["gains"]),2)
        self.assertTrue(report["summary"]["eligible"])
        self.assertGreater(runner.assets.hits,4)
        project.bake(trial,d/"baked",evidence=report,replay=replay_check(report,runner))
        self.assertTrue((d/"baked/model/image.npz").is_file())

    def test_ctc_repeat_order(self):
        x=np.eye(4)[[1,1,0,1,2,3,3]]
        self.assertEqual(ctc(x,tokens=["","A","|","B"],blank=0,separator="|"),"AA B")

    @unittest.skipUnless(has("onnx","onnxruntime","soundfile"),"ONNX and audio")
    def test_audio_through_exported_ctc(self):
        import onnx
        import soundfile as sf
        from onnx import helper as h,numpy_helper as nh
        d=self.root
        samples=np.array([0.,.75,.75,0.,-.75,-.75,0.],np.float32)
        sf.write(d/"voice.wav",samples,16000,subtype="PCM_16")
        model=h.make_model(h.make_graph([
          h.make_node("Unsqueeze",["pcm","axis"],["feat"]),
          h.make_node("MatMul",["feat","w"],["logits"]),
          h.make_node("Add",["logits","b"],["res"])],"polarities",
          [h.make_tensor_value_info("pcm",1,["n",7])],[h.make_tensor_value_info("res",1,["n",7,3])],
          [nh.from_array(np.array([2],np.int64),"axis"),
           nh.from_array(np.array([[0.,-1.,1.]],np.float32),"w"),
           nh.from_array(np.array([.12,0.,0.],np.float32),"b")]),
          opset_imports=[h.make_opsetid("",17)],ir_version=9)
        onnx.save(model,d/"voice.onnx")
        project=Project(d/"voice.onnx",d/"h")
        rev=project.stage(dict(edits=[dict(op="scale",target="w",scale=-1)]))
        runner=runner_from_config(dict(type="media",kind="audio",settings=dict(rate=16000),
                       runtime=dict(type="onnx",task="values",layers=["feat"]),
                       decode=dict(tokens=["","A","B"],blank=0)),assets=d)
        spec=pin_panel(d,dict(split="test",batches=[1,2],cases=[
                dict(id=str(k),input=dict(asset="voice.wav",view=dict(gain_db=k)),
                     accept=["AB"],grade="cer",tolerance=0.,max_drift=0.)for k in (-6,-1)]))
        result=evaluate(project,rev,spec,runner)
        self.assertTrue(result["summary"]["eligible"])
        self.assertEqual(result["summary"]["sources"]["groups"],1)
        self.assertEqual(result["summary"]["candidate"],2)
        item=spec["cases"][0]["input"]
        with self.assertRaisesRegex(WorkshopError,"clip"):
            runner.assets.read(dict(item,view={"gain_db":12.}))
        with self.assertRaisesRegex(WorkshopError,"rate"):
            Assets(d,"audio",dict(rate=8000)).read(item)
        project.bake(rev,d/"export",evidence=result,replay=replay_check(result,runner))
