from pathlib import Path
import json
import tempfile
import unittest
import importlib.util
from wsp_tools.wsp_causebook import analyze


class Masks(unittest.TestCase):
    def test_named_three(self):
        data=dict(ids=["different"],active=["attention","voice"],order=["voice","joint","attention"],
            rows=[dict(mask=k,margins=[v],choices=[int(v>0)])
                  for k,v in (("000",1),("001",2),("100",3),("101",1.4))])
        self.assertEqual(analyze(data)[0]["cases"]["different"]["state"],"sign reversal")
        data.pop("order")
        with self.assertRaises(ValueError):
            analyze(data)


@unittest.skipUnless(importlib.util.find_spec("torch")and importlib.util.find_spec("safetensors"),"Torch")
class Topology(unittest.TestCase):
    def setUp(self):
        import torch
        from safetensors.torch import save_file
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.d=Path(temp.name)
        torch.manual_seed(536)
        self.names=["mixers.blue","speaker"]
        self.base=self.d/"entry.safetensors"
        self.port=self.d/"ports.safetensors"
        save_file({"protect":torch.eye(9)[:,:1].contiguous()},self.port)
        for i,f in enumerate([self.base,self.d/"first.safetensors",self.d/"second.safetensors"]):
            state={}
            for key in self.names:
                state[key+".lora_A.weight"]=torch.randn(3,9)
                state[key+".lora_B.weight"]=torch.randn(9,3)
            save_file(state,f,metadata=dict(wsp_scales=json.dumps({k:i+1 for k in self.names})))

    def test_diagnostics_and_scales(self):
        import torch
        from safetensors.torch import save_file,load_file
        from wsp_tools.wsp_surgery_doctor import inspect_adapter
        from wsp_tools.wsp_signal_tracer import SignalConnectionTracer
        layout={"speaker.lora_A.weight":dict(shape=[3,9],dtype="float32")}
        info=inspect_adapter(self.base,wsp_path=self.port,ports=["protect"],expected=layout)
        self.assertEqual(info["num_modules"],2)
        self.assertNotEqual(info["verdict"],"FAIL")
        self.assertEqual(inspect_adapter(self.base,expected={"missing":[4]})["verdict"],"FAIL")
        save_file(load_file(self.base),self.d/"alternate.safetensors",
                  metadata=dict(wsp_scales=json.dumps({n:2 for n in self.names})))
        different=inspect_adapter(self.d/"alternate.safetensors",self.base)
        self.assertAlmostEqual(different["modules"]["speaker"]["relative_drift"],1)
        x=SignalConnectionTracer().trace_bundle(self.base,module_links=[tuple(self.names)])
        self.assertEqual(x["num_edges_traced"],1)
        self.assertEqual(x["top_connected_wires"][0]["edge_kind"],"declared")
        with self.assertRaises(ValueError):
            SignalConnectionTracer().trace_bundle(self.base,module_links=[("speaker","fake")])

    def test_nonlegacy_reserve_compatible_with_bake(self):
        from wsp_tools.wsp_precision import blend_named
        from safetensors.torch import load_file,save_file
        from workshop_core import Project
        from workshop_core.adapters import stage_lora
        import torch
        out=self.d/"mixed.safetensors"
        doc=blend_named(self.base,self.d/"first.safetensors",self.d/"second.safetensors",out,
               ["speaker"],slots=1,port_path=self.port,ports=["protect"])
        self.assertEqual(set(doc["modules"]),{"speaker"})
        after=load_file(out)
        before=load_file(self.base)
        for k in before:
            if k.startswith("speaker"):self.assertFalse(torch.equal(before[k],after[k]))
            else:self.assertTrue(torch.equal(before[k],after[k]))
        host=self.d/"weights.safetensors"
        save_file({k+".weight":torch.randn(9,9)for k in self.names},host)
        j=Project(host,self.d/"ws")
        r=stage_lora(j,out)
        j.bake(r["revision"],self.d/"bake",weights_only=True)
        fresh=load_file(self.d/"bake/model/weights.safetensors")
        for k in self.names:
            want=load_file(host)[k+".weight"]+after[k+".lora_B.weight"]@after[k+".lora_A.weight"]
            torch.testing.assert_close(fresh[k+".weight"],want)

    def test_dense_fusion_without_fixed_ports(self):
        from wsp_tools.wsp_fwsp import fwsp_fuse_reasoning_into_coding
        from safetensors.torch import load_file
        from wsp_tools.wsp_factors import read_scales
        from pathlib import Path
        import torch
        out=self.d/"fused.safetensors"
        report=fwsp_fuse_reasoning_into_coding(str(self.base),str(self.d/"first.safetensors"),
                                               str(out),rank_limit=1,targets=["speaker"])
        self.assertEqual(report["modules_fused"],1)
        self.assertEqual(read_scales(out,self.names),{k:1 for k in self.names})
        self.assertEqual(load_file(out)["speaker.lora_A.weight"].shape,(4,9))
        self.assertTrue(torch.equal(load_file(self.base)["speaker.lora_B.weight"],
                                      load_file(out)["speaker.lora_B.weight"][:,:3]))

    def test_adaptive_visits(self):
        import torch
        from wsp_tools.wsp_computer_use_loop import ComputerUseLoopEngine
        from wsp_tools.inkling_loop_graft import InklingLoopLayerImplant, MockInkling2LoopModel
        net=MockInkling2LoopModel(31,48,92,layer_count=5,span=(1,3),visits=4).eval()
        x=torch.tensor([[0,8,2]])
        initial=net(x)
        probe=InklingLoopLayerImplant(48,visits=4)
        probe.attach(net.layers[2])
        torch.testing.assert_close(net(x),initial,atol=0,rtol=0)
        vector=torch.zeros(probe.alu3.H)
        for k in [probe.alu3.OFF_PASS,probe.alu3.OFF_OP,probe.alu3.OFF_COL]:vector[k]=1.
        vector[probe.alu3.OFF_A]=6.
        vector[probe.alu3.OFF_B]=4.
        probe.arm_for_token(vector)
        self.assertFalse(torch.equal(net(x),initial))
        self.assertEqual(probe._loop_pass_idx,4)
        torch.testing.assert_close(probe.last_result_state,probe.alu3(vector))
        probe.detach()
        torch.testing.assert_close(net(x),initial,atol=0,rtol=0)
        engine=ComputerUseLoopEngine(48,max_inner_passes=4)
        s=engine.run_adaptive_loop_on_twin(net,x,[.5],interrupt_at_pass=(1,"user_stop"))
        self.assertEqual(s["passes_run"],1)
        self.assertTrue(s["logits_finite"])

    def test_calculator_bridge_separates_every_prompt(self):
        import torch
        from wsp_tools.wsp_calc import TokenStreamCalcBridge
        class Characters:
            eos_token_id=0
            def __len__(self):return 128
            def encode(self,text,**kw):return list(text.encode())
            def decode(self,ids,**kw):return bytes(ids).decode().replace("\0","")
        net=TokenStreamCalcBridge(Characters())
        expressions=["14+87=","not active","189//10=","1234567+5=","1+2*3=",
                    "14+87=10","14+87=9","15/0=","15/7=","14/7=","5-27="]
        data=torch.tensor([list(s.ljust(15,"\0").encode())for s in expressions])
        scores=net.compute_logit_delta(data,128,torch.float32)
        self.assertEqual(list(map(int,scores.argmax(1))),[49,0,49,0,0,49,0,0,0,50,45])
        self.assertTrue(torch.equal(scores[[1,3,4,6,7,8]],torch.zeros(6,128)))
        for inp in [(-1,2,"+"),(9999999,5,"*"),(3,0,"/")]:
            with self.assertRaises(ValueError):net.alu.encode_registers(*inp)
