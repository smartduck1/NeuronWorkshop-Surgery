"""Round-trip adapter bundles from new model shapes and explicit target names."""
from pathlib import Path
from tempfile import TemporaryDirectory
import importlib.util, json, unittest
import numpy as np

from workshop_core import Project
from workshop_core.common import WorkshopError
from workshop_core.history import undo
from workshop_core.adapters import stage_lora


@unittest.skipUnless(all(importlib.util.find_spec(m) for m in ("torch","safetensors")),"tensor bundle extras")
class Bundles(unittest.TestCase):
    def setUp(self):
        from safetensors.torch import save_file
        import torch
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.write=save_file
        self.paths=[self.root/f"source {i}.safetensors" for i in range(2)]
        self.sources=list(zip(["depth","wind"],self.paths,[2.,-.5]))
        self.A=torch.tensor([[1.,0.,0.],[1.,1.,0.]])
        self.B=torch.tensor([[1.,2.],[3.,-2.],[1.,0.],[0.,1.],[-4.,1.]])
        self.names={"f1":"embed","f2":"embed"}
        for i,p in enumerate(self.paths):
            prefix=f"f{i+1}"
            self.write({prefix+".lora_A":self.A[i:i+1].clone(),prefix+".lora_B":self.B[:,i:i+1].contiguous()},str(p),
                  metadata={"wsp_scales":json.dumps({prefix:[.25,4][i]})})
        self.out=self.root/"output.safetensors"

    def test_sum_scales_bake_and_exact_restore(self):
        from wsp_tools.pack_strata_implants import bundle
        from safetensors.torch import load_file
        import torch
        table=bundle(self.sources,self.out,names=self.names)
        self.assertEqual(table["embed"]["rank"],2)
        with self.assertRaises(FileExistsError):
            bundle(self.sources,self.out,names=self.names)
        w=torch.arange(15,dtype=torch.float32).reshape(5,3)
        base=self.root/"new model.safetensors"
        self.write({"embed.weight":w},str(base))
        old=base.read_bytes()
        project=Project(base,self.root/"history")
        rev=stage_lora(project,self.out)["revision"]
        expected=w+.5*self.B[:,0:1]@self.A[:1]-2*self.B[:,1:]@self.A[1:]
        np.testing.assert_array_equal(project.read("embed.weight",rev),expected.numpy())
        for p in [self.out,*self.paths]:
            p.unlink()
        receipt=project.bake(rev,self.root/"final",weights_only=True)
        base.unlink()
        got=load_file(str(self.root/"final/model"/receipt["entry"]))
        self.assertTrue(torch.equal(got["embed.weight"],expected))
        undo(self.root/"final",self.root/"history",self.root/"restore")
        self.assertEqual((self.root/"restore/model"/base.name).read_bytes(),old)

    def test_priority_scales_and_remapped_base(self):
        from wsp_tools.pack_strata_implants import load_pairs
        from wsp_tools.wsp_surgery_toolkit import AdapterInterferenceAuditor
        import torch
        base=self.root/"old.safetensors"
        self.write({k+s:t.clone()for k in ["embed","kept"] for s,t in
                    [(".lora_A.weight",self.A),(".lora_B.weight",self.B)]},str(base),
                   metadata={"wsp_scales":json.dumps({"embed":40,"kept":.125})})
        check=AdapterInterferenceAuditor(self.sources,names=self.names)
        self.assertEqual(check.audit_sources()["high_or_destructive"],1)
        record=check.build_deconflicted_bundle(base,self.out)
        self.assertEqual(record["deconflicted_targets"]["embed"]["max_input_overlap_after"],0.)
        slots=load_pairs(self.out)
        a,b=slots["embed"]
        torch.testing.assert_close(b@a,.5*self.B[:,0:1]@self.A[:1]-2.3*self.B[:,1:]@torch.tensor([[0.,1.,0.]]))
        a,b=slots["kept"]
        torch.testing.assert_close(b@a,.125*self.B@self.A)

    def test_refuse_disappearing_or_extra_tensors(self):
        from wsp_tools.pack_strata_implants import bundle
        from wsp_tools.wsp_surgery_toolkit import AdapterInterferenceAuditor
        same=[self.sources[0],("other",self.paths[0],-2.)]
        with self.assertRaisesRegex(WorkshopError,"discard"):
            AdapterInterferenceAuditor(same).build_deconflicted_bundle(None,self.out)
        with self.assertRaisesRegex(WorkshopError,"cancel"):
            bundle(same,self.out)
        with self.assertRaisesRegex(WorkshopError,"Unused"):
            bundle(self.sources,self.out,names=dict(self.names,x="missing"))
        extra=self.root/"extra.safetensors"
        self.write({"m.lora_A":self.A,"m.lora_B":self.B,"extra":self.B.clone()},str(extra))
        with self.assertRaisesRegex(WorkshopError,"Extra state"):
            bundle([("x",extra,1.)],self.out)
        self.assertFalse(self.out.exists())

    def test_carry_borrow_and_limits(self):
        import torch
        from wsp_tools.pack_strata_implants import build_exact_carry_relu_weights,build_code_coherence_relu_weights
        a,c,b=build_exact_carry_relu_weights(5,max_k=3)
        values=torch.tensor([[10.,9,9,9,9],[-1.,0,0,0,1],[22.,13,99,1,-1]])
        powers=torch.tensor([1.,10.,100.,1000.,10000.])
        before=(values@powers)%100000
        for _ in range(8):
            values=values+torch.relu(values@a.T+c)@b.T
        self.assertTrue(torch.equal(before,(values@powers)%100000))
        self.assertTrue(bool(((values>=0)&(values<=9)).all()))
        with self.assertRaises(WorkshopError):
            build_exact_carry_relu_weights(512,1024)
        a,c,b=build_code_coherence_relu_weights()
        x=torch.zeros(16)
        x[:3]=torch.tensor([2.,1.,-1.])
        self.assertEqual((b@torch.relu(a@x+c))[:4].tolist(),[1.,1.,0.,1.])
