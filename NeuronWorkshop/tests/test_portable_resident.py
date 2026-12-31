from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import tempfile
import unittest
import numpy as np

from workshop_core import Project,Resident,TorchProgram,checkout,preview
from workshop_core.common import WorkshopError
from workshop_core.tree import save_tree
from workshop_core.runners import Sequential,response

try:import torch
except ImportError:torch=None


class ResidentTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.t=Path(tmp.name)
        self.src=save_tree(dict(w=np.diag([.5,1.]).astype("f4"),bias=np.zeros(2,"f4"),
                                count=np.array([2,3],"i8")),self.t/"source")
        self.live=Resident.open(self.src,self.t/"history",cache_bytes=40)
        self.plan=dict(edits=[dict(target="w",op="add",slice=[0,0],value=1.5)])
        self.base=self.live.view()
        self.rev=self.live.stage(self.plan)
        self.proj=self.live.project

    def test_views_share_only_immutable_values(self):
        a=self.base
        b=self.live.view()
        self.assertIs(a["bias"],b["bias"])
        self.assertIsNot(a["w"],b["w"])
        self.assertEqual(a["w"][0,0],.5)
        self.assertEqual(b["w"][0,0],2.)
        for value in (a["w"],b["w"],b["count"]):
            with self.assertRaises(ValueError):value.setflags(write=True)
        stats=self.live.stats()
        self.assertGreater(stats["hits"],2)
        self.assertLessEqual(stats["bytes"],stats["limit"])
        self.assertEqual(list(b["count"]),[2,3])
        with self.assertRaises(KeyError):a["missing"]
        self.live.clear()
        self.assertFalse(self.live.stats()["entries"])

    def test_failed_temporary_selection(self):
        with self.assertRaises(RuntimeError):
            with self.live.using("base")as view:
                self.assertEqual(view.revision,"base")
                self.live.stage(self.plan)
                raise RuntimeError("abort")
        self.assertEqual(self.live.revision,self.rev)
        value=self.live.run(lambda state,x:state["w"]@x,[1,1])
        np.testing.assert_array_equal(value,[2,1])
        self.assertEqual(self.live.view("base")["w"][0,0],.5)

    def test_parallel_pinned_views(self):
        revs=["base",self.rev]*30
        with ThreadPoolExecutor(4)as pool:
            numbers=list(pool.map(lambda r:self.live.run(lambda a:a["w"][0,0],revision=r),revs))
        self.assertEqual(numbers,[.5,2.]*30)

    def test_reload_base_tamper(self):
        self.live.view()["w"]
        with self.src.open("ab")as f:f.write(b"x")
        with self.assertRaises(WorkshopError):
            self.live.run(lambda x:x["w"])

    def test_native_temp_lifetime(self):
        with checkout(self.proj,self.rev)as path:
            self.assertTrue(path.exists())
            self.assertNotEqual(path,self.src)
        self.assertFalse(path.exists())
        with self.assertRaises((WorkshopError,ValueError)):
            with checkout(self.proj,self.rev)as path:path.write_bytes(b"")
        self.assertFalse(path.exists())
        self.proj.verify(self.rev)

    def test_end_to_end_preview_and_bake(self):
        cfg=Sequential([{"weight":"w","bias":"bias"}],trace=True)
        raw=dict(inputs=[[1,1],[0,1]],batch_size=2,repeats=2)
        q=preview(self.proj,self.rev,raw,cfg)
        self.assertFalse(q["graded"])
        self.assertEqual(q["rows"][0]["first"],0)
        self.assertTrue(q["rows"][0]["layers"])
        self.assertIsNone(q["rows"][1]["first"])
        self.assertGreater(q["cache"]["hits"],1)
        self.assertEqual(q["cache"]["decoded_bytes"],16+16+8)
        with self.assertRaises(WorkshopError):
            self.live.bake(self.t/"invalid",evidence=q)
        self.assertFalse((self.t/"invalid").exists())
        self.live.bake(self.t/"baked",weights_only=True)
        self.assertTrue((self.t/"baked"/"model"/self.src.name).exists())

    def test_preview_external_worker(self):
        class Foreign:
            identity="test-native"
            def __call__(self,path,req):
                assert Path(path).is_file()
                return response(req,[dict(id=x["id"],answer="new" if req["repeat"]else "old",
                                 stop="length" if req["repeat"]else "stop")for x in req["items"]])
        view=preview(self.proj,self.rev,dict(inputs=["sample text"]),Foreign())
        self.assertFalse(view["rows"][0]["complete"])
        self.assertFalse(view["rows"][0]["repeated_same"])
        self.assertIsNone(view["cache"])


@unittest.skipUnless(torch is not None,"requires torch")
class TorchTests(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root=Path(t.name)

    def test_audio_convolution_and_running_buffers(self):
        model=torch.nn.Sequential(torch.nn.Conv1d(1,3,4),torch.nn.BatchNorm1d(3),torch.nn.GELU()).eval()
        waveform=torch.linspace(-1,1,80).reshape(1,1,80)
        state=model.state_dict()
        before={k:v.clone()for k,v in state.items()}
        src=save_tree(state,self.root/"src")
        live=Resident.open(src,self.root/"history")
        program=TorchProgram(model)
        base=live.run(program,waveform)
        self.assertTrue(torch.equal(base,model(waveform)))
        live.stage(dict(edits=[dict(target="0.weight",op="add",slice=[1,0,1],value=.9)]))
        edited=live.run(program,waveform)
        self.assertFalse(torch.equal(base,edited))
        self.assertTrue(torch.equal(base[:,0],edited[:,0]))
        self.assertTrue(torch.equal(base,live.run(program,waveform,revision="base")))
        self.assertTrue(all(torch.equal(before[k],v)for k,v in model.state_dict().items()))

    def test_one_storage_for_tied_readout(self):
        class Tied(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.emb=torch.nn.Embedding(9,4)
                self.head=torch.nn.Linear(4,9,bias=False)
                self.head.weight=self.emb.weight
            def forward(self,x):return self.head(self.emb(x))
        tied=Tied().eval()
        src=save_tree({"emb.weight":tied.emb.weight},self.root/"src")
        live=Resident.open(src,self.root/"history")
        p=TorchProgram(tied,copy_model=False)
        x=torch.tensor([[1,2,3]])
        good=tied(x).detach()
        self.assertTrue(torch.equal(live.run(p,x),good))
        live.stage(dict(edits=[dict(target="emb.weight",op="add",slice=[1,2],value=2)]))
        after=live.run(p,x)
        self.assertFalse(torch.equal(after,good))
        self.assertIs(tied.emb.weight,tied.head.weight)
        self.assertTrue(torch.equal(good,tied(x)))
        src=save_tree(tied.state_dict(),self.root/"two")
        second=Resident.open(src,self.root/"other")
        second.stage(dict(edits=[dict(target="head.weight",op="add",slice=[1,2],value=2)]))
        with self.assertRaisesRegex(WorkshopError,"tied"):
            second.run(p,x)

    def test_skip_unconnected_weight_refused(self):
        model=torch.nn.Linear(2,2,bias=False).eval()
        src=save_tree({"input":model.weight,"unused":torch.ones(3)},self.root/"src")
        live=Resident.open(src,self.root/"history")
        p=TorchProgram(model,names={"weight":"input"})
        x=torch.ones(2)
        self.assertTrue(torch.equal(model(x),live.run(p,x)))
        live.stage(dict(edits=[dict(target="unused",op="add",slice=[0],value=1)]))
        with self.assertRaisesRegex(WorkshopError,"connected"):
            live.run(p,x)
