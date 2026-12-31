"""Portable checks for legacy circuit functions, free of local model/data dependencies."""
import importlib.util as util
import tempfile
from pathlib import Path
import unittest

enabled=all(util.find_spec(x) for x in ("torch","safetensors"))
if enabled:
    import torch
    from torch import nn


@unittest.skipUnless(enabled,"requires torch and safetensors")
class Circuits(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(261)
    def test_registers(self):
        from wsp_tools.wsp_automata import LoopedCharBracketAutomaton,LoopedBitwiseALU,LoopedGraphBellmanFordALU
        from wsp_tools.wsp_calc import LoopedWeightALU
        from wsp_tools.wsp_numtheory import LoopedNumberTheoryALU
        from wsp_tools.wsp_linalg import LoopedLinearSystemALU
        from wsp_tools.wsp_coding import LoopedSystemsCodeALU,LoopedRegexAndSliceALU
        self.assertEqual(LoopedCharBracketAutomaton().analyze_text("ar(r)oy[]")["char_count"],2)
        self.assertEqual(LoopedBitwiseALU().run_op(11,6,"xor"),13)
        self.assertEqual(LoopedGraphBellmanFordALU().shortest_paths(3,[(0,1,4.),(1,2,2.)],0),[0,4,6])
        self.assertEqual(LoopedNumberTheoryALU().pow_mod(7,3,5),3)
        self.assertEqual(LoopedNumberTheoryALU().gcd(8,12),4)
        roots,_=LoopedLinearSystemALU().solve([[2.,1.],[1.,2.]],[4.,5.])
        for actual,expected in zip(roots,[1,2],strict=True):self.assertAlmostEqual(actual,expected,places=10)
        alu=LoopedWeightALU()
        self.assertEqual(alu.decode_registers(alu(alu.encode_registers(34,17,"*"))),(578,0))
        self.assertEqual(LoopedSystemsCodeALU().byte_swap_32(0x23456789),0x89674523)
        self.assertEqual(LoopedRegexAndSliceALU.py_slice("abcdef",1,5,2),"bd")

    def test_compiler(self):
        from wsp_tools.wsp_math_engine import LoopedScientificALU,compile_expr_to_rpn,encode_rpn_batch
        from wsp_tools.wsp_compiler import CircuitGraph
        ops,imm,loops=encode_rpn_batch(compile_expr_to_rpn("(1+2)*3"),[0.])
        y=LoopedScientificALU()(ops,imm,max_loops=loops)
        self.assertAlmostEqual(y.item(),9,places=5)
        g=CircuitGraph()
        a,b=g.input(),g.input()
        c=g.compile([g.mul(a,b)])
        self.assertEqual(c(torch.tensor([[3.,4.]])).item(),12.)

    def test_clocks(self):
        from wsp_tools.wsp_time_sense import InnerLoopTimeSense
        from wsp_tools.wsp_pulse_clock import OrthogonalOscillatorBank
        from wsp_tools.wsp_backward_goal import BackwardGoalEngine
        from wsp_tools.wsp_metacog import MetacogLoopController
        osc=OrthogonalOscillatorBank(dt_unit=.125)
        osc.pulse_ticks(4)
        self.assertAlmostEqual(osc.elapsed_sec,.5)
        self.assertGreater(InnerLoopTimeSense(hidden_size=256).advance_time(.1)["pulse_decay"],0)
        b=BackwardGoalEngine(hidden_size=256)
        b.set_goal("sort",["ascending"])
        self.assertTrue(b.inspect_goal("sort"))
        self.assertIn("action",MetacogLoopController().observe_pass(torch.ones(256)))

    def test_constraints(self):
        from wsp_tools.wsp_logic import NeuralSATEngine
        from wsp_tools.wsp_bayes import BayesianCausalEngine
        from wsp_tools.wsp_computer_use_loop import ExternalCommandPolicyGuard
        b=BayesianCausalEngine(hidden_size=128)
        b.set_prior("test",.25)
        self.assertAlmostEqual(b.update_evidence("test",.8,.2)["posterior"],4/7,places=5)
        sat=NeuralSATEngine()
        self.assertTrue(sat.solve_sat(2,[[1],[-1,2]])["verified"])
        self.assertFalse(sat.solve_sat(1,[[1],[-1]])["sat"])
        policy=ExternalCommandPolicyGuard()
        policy.trigger_kill_switch()
        self.assertFalse(policy.authorize("noop","editor")["allowed"])

    def test_steady_control(self):
        from wsp_tools.wsp_continuous_runtime import ContinuousCognitiveLoop
        from wsp_tools.wsp_motherboard import WSPMotherboard
        from wsp_tools.wsp_router import WSPBusRouter
        from wsp_tools.wsp_rolling_scratchpad import RollingScratchpadWeights
        from wsp_tools.wsp_fastweights import InLoopFastWeightBlock
        from wsp_tools.wsp_live_port import encode_text_vec
        mb=WSPMotherboard(hidden_size=256)
        self.assertTrue(mb.parameter_breakdown())
        transition=ContinuousCognitiveLoop(mb)
        self.assertTrue(transition.push_user_input("hello"))
        self.assertEqual(WSPBusRouter(mb).route_and_execute("7^3 mod 5 =")[1],"3")
        note=RollingScratchpadWeights(hidden_size=256,n_slots=4)
        note.write_note("color","green")
        self.assertEqual(len(encode_text_vec("red green blue",16)),16)
        fw=InLoopFastWeightBlock(128)
        fw.bind_scalar("price",13)
        self.assertAlmostEqual(fw.read_scalar("price"),13,places=4)

    def test_physics(self):
        from wsp_tools.wsp_micro_sim import InLoopPhysicsMicroSim
        from wsp_tools.wsp_spatial3d import QuaternionSO3ALU
        engine=InLoopPhysicsMicroSim(hidden_size=256)
        i=engine.add_body(pos=(0,5,0),vel=(1,0,0))
        engine.step_symplectic(.05)
        self.assertAlmostEqual(engine.W_sim_state[i,0].item(),.05,places=5)
        q=QuaternionSO3ALU()
        v=q.rotate_vec(q.from_axis_angle([0,0,1],90),torch.tensor([1.,0.,0.]))
        self.assertAlmostEqual(v[1].item(),1.,places=5)

    def test_bridge_unequal_widths(self):
        from wsp_tools.wsp_dual_brain_bridge import OrthogonalLatentBridge
        from wsp_tools.wsp_whitematter_train import WhiteMatterKVSourceMixer
        from wsp_tools.wsp_qwen4_lora_train import ParallelResidualOrthLoRA
        from wsp_tools.wsp_joint_v3_train import OrthogonalSurgicalLoRA
        from wsp_tools.wsp_vision_transplant import find_vision_layers
        from wsp_tools.inkling_loop_graft import MockInkling2LoopModel
        a=torch.randn(2,20)
        m=OrthogonalLatentBridge(20,16,5,V_forb_a=torch.stack([a[0],a[0]]))
        self.assertLess(m.max_crosstalk(),1e-5)
        z,delta=m.send_a_to_b(a)
        self.assertEqual(tuple(delta.shape),(2,1,16))
        self.assertEqual(tuple(z.shape),(2,5))
        _,back=m.send_b_to_a(delta)
        self.assertEqual(tuple(back.shape),(2,1,20))
        self.assertLess((a[0]@back[0,0]).abs(),1e-5)
        mixer=WhiteMatterKVSourceMixer(3,20,top_down_rank=4)
        mix=mixer.mix_weights(a[:,None,:])
        self.assertTrue(torch.allclose(mix.sum(-1),torch.ones(2,1,3)))
        lora=ParallelResidualOrthLoRA(20,rank=3)
        self.assertEqual(lora.delta(a).shape,a.shape)
        base=nn.Linear(20,8)
        ad=OrthogonalSurgicalLoRA(base,20,8,rank=2)
        self.assertTrue(torch.equal(ad(a),base(a)))
        net=nn.Module()
        net.visual=nn.Module()
        net.visual.blocks=nn.ModuleList([base])
        self.assertIs(find_vision_layers(net)[0],net.visual.blocks)
        sample=MockInkling2LoopModel(vocab_size=11,hidden_size=16,ff_size=32)
        self.assertEqual(tuple(sample(torch.ones((1,2),dtype=torch.long)).shape),(1,2,11))

    def test_storage(self):
        from wsp_tools.layer_doctor import block_quant_dequant
        from wsp_tools.wsp_precision import refine_rows
        from wsp_tools.wsp import merge_ties
        from wsp_tools.wsp_watchdog import ActivationHealthWatchdog
        from wsp_tools.weight_xray import LiveWeightDebugger
        mat=torch.randn(4,17)
        self.assertLess((block_quant_dequant(mat,"q8")-mat).abs().max(),.03)
        basis=torch.eye(17,dtype=torch.float64)[:,:1]
        mat[:,0]*=.0001
        revised=refine_rows(mat.half(),basis,iterations=3)
        self.assertLess(revised[:,0].norm(),mat[:,0].norm())
        self.assertTrue(torch.allclose(merge_ties([mat,mat],[1,1],density=1),mat))
        self.assertTrue(torch.allclose(merge_ties([mat,mat],[1,1],1,reduction="sum"),2*mat))
        self.assertEqual(merge_ties([mat,-mat],[.5,.5],1).abs().sum(),0)
        with self.assertRaises(ValueError):merge_ties([mat,mat],[1],1)
        guard=ActivationHealthWatchdog(max_norm=2)
        fixed,status=guard.sanitize(torch.tensor([[float("inf"),1.,-3.]]))
        self.assertIn("repaired",status)
        self.assertLessEqual(fixed.norm(),2.00001)
        net=nn.Sequential(nn.Linear(17,5),nn.Tanh())
        with LiveWeightDebugger(net) as probe:
            net(mat)
        self.assertTrue(probe.records)
        self.assertFalse(net[0]._forward_hooks)

    def test_answer_and_source(self):
        from wsp_tools.wsp_code_drag import CodeGraphDRAG
        from wsp_tools.wsp_frontier_eval import grade_answer
        from wsp_tools.wsp_bench_hard import build_hard_40_suite
        from wsp_tools.wsp_motherboard import WSPMotherboard
        self.assertEqual(len(build_hard_40_suite(WSPMotherboard(hidden_size=256))),40)
        item={"eval_type":"math_int","expected":25}
        self.assertFalse(grade_answer(item,"125"))
        self.assertFalse(grade_answer(item,"25 or 37"))
        self.assertTrue(grade_answer(item,"25"))
        with tempfile.TemporaryDirectory() as d:
            src=Path(d)/"sources"
            src.mkdir()
            (src/"model.py").write_text("def hidden_norm(x):\n    return x*x\n","utf-8")
            i=CodeGraphDRAG(str(src),str(Path(d)/"data"))
            self.assertEqual(i.index()["files_indexed"],1)
            self.assertIn("model.py",i.sweep("hidden_norm"))
