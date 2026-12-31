"""Independent algebra checks and mixed-batch neural arithmetic on CPU."""
import importlib.util
import tempfile
import unittest
from pathlib import Path
import numpy as np
from workshop_core.arithmetic import compile_rpn, validate_rpn, check_observations


class Compiler(unittest.TestCase):
    def test_power_associativity_and_unary(self):
        for text,result in [("-2^2",-4.),("(-2)^2",4.),("2^3^2",512.),
                            ("-2^-3",-.125),("2^(1+2)",8.),("2^-1",.5),
                            ("sqrt(4) + .5",2.5),("2(4+3)",14.),("tan(3^2)",np.tan(9.))]:
            tape=compile_rpn(text)
            self.assertTrue(check_observations(tape,[0.],[result])[0],text)
            self.assertFalse(check_observations(tape,[0.],[result+.5])[0],text)

    def test_bad_domains_and_malformed_programs(self):
        self.assertFalse(check_observations(compile_rpn("1/0"),[0.],[1572864.])[0])
        valid=check_observations(compile_rpn("1/x"),[0.,1.,2.],[0.,1.,.5])
        self.assertEqual(valid.tolist(),[False,True,True])
        for expr in ["",")(","1..2","x="+"3","sin()","1 2","3+","1e500","+"*2000+"2",
                     "tan("*9+"1"+")"*9,"sqrt(1,2)","1+foo(x)"]:
            with self.subTest(expr=expr[:30]),self.assertRaises(ValueError):
                compile_rpn(expr)
        for tape in [[("+",None)],[("PUSH",1.)]*9,[("X",None)]]:
            with self.assertRaises(ValueError):
                validate_rpn(tape)


class Tokenizer:
    def decode(self,ids,skip_special_tokens):
        return "".join(chr(n)for n in ids if n)
    def encode(self,text,add_special_tokens):
        return list(map(ord,text))


@unittest.skipUnless(importlib.util.find_spec("torch"),"requires torch")
class NeuralMath(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from wsp_tools.wsp_math_engine import LoopedGraphingEngine
        cls.graph=LoopedGraphingEngine(device="cpu")

    def test_nested_power_and_invalid_domains(self):
        for text,result in [("-2^2",-4.),("2^3^2",512.),("2^(1+2)",8.),("2^-1",.5)]:
            self.assertAlmostEqual(self.graph.eval_expr(text),result,places=4)
        for text in ["sqrt(-1)","1/0","sin(x)"]:
            with self.assertRaises(ValueError):
                self.graph.eval_expr(text)

    def test_tokenizer_batch_and_unchanged_other_rows(self):
        import torch
        from wsp_tools.wsp_math_engine import ScientificLoopBridge
        bridge=ScientificLoopBridge(Tokenizer(),self.graph.alu)
        lines=["What is 2^(1+2) =","Please continue", "1/0=", "1+2=4", "3*4=1","2+3=5","9"*250,"x+4="]
        tokens=torch.tensor([[0]*(256-len(s))+list(map(ord,s))for s in lines])
        expected=torch.zeros(len(lines),128)
        for i,ch in [(0,"8"),(4,"2"),(5,"\n")]:
            expected[i,ord(ch)]=100.
        torch.testing.assert_close(bridge.compute_logit_delta(tokens,128,torch.float32),expected)
        self.assertFalse(bridge.compute_logit_delta(tokens[:1],8,torch.float32).any())

    @unittest.skipUnless(importlib.util.find_spec("PIL") and importlib.util.find_spec("safetensors"),"optional graph extras")
    def test_graph_png_and_invalid_rows(self):
        from PIL import Image
        report=self.graph.analyze_function("x^2-1",-1.,1.,21)
        self.assertEqual(report["roots"],[-1.,1.])
        self.assertAlmostEqual(report["integral"],-4./3.,places=5)
        with self.assertRaises(ValueError):
            self.graph.analyze_function("x",-1.,1.,20)
        other=self.graph.analyze_function("1/x",-1.,1.,21)
        self.assertEqual(other["roots"],[])
        self.assertFalse(np.isfinite(other["integral"]))
        with tempfile.TemporaryDirectory()as tmp:
            file=Path(tmp)/"graph.png"
            self.assertTrue(self.graph.save_png_plot([report,other],file))
            with Image.open(file)as image:
                self.assertEqual(image.format,"PNG")
                image.verify()
            with self.assertRaises(FileExistsError):
                self.graph.save_png_plot([report],file)
