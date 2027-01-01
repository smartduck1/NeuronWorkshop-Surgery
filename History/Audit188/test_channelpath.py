"""No files or downloads. Check the real normalized, depth-changing model on CPU."""
import copy
import unittest
import torch
import wsp_channelpath as w

class ChannelPathTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        torch.set_num_threads(1)
        self.a=w.fit.Paper((3,4,5,6)).eval()
        self.b=copy.deepcopy(self.a)
        self.x=torch.randn(2,3,24,32)
        with torch.no_grad():
            for name,(conv,bn) in w.pair(self.b).items():
                if name.startswith('wide.'):continue
                conv.weight.add_(.1*torch.randn_like(conv.weight))
                if bn is not None:
                    bn.running_var.mul_(.36)
                    bn.running_mean.add_(.35)
                    bn.weight.mul_(1.13)
                else:conv.bias.add_(.1)
    def test_endpoints_and_unchanged(self):
        before=copy.deepcopy(self.a.state_dict())
        for value,parent in ((0,self.a),(1,self.b)):
            mix=w.construct(self.a,self.b,value)
            rates=w.gates(mix)
            for k,g in rates.items():
                if k.startswith('wide.'):self.assertEqual(float(g.abs().max()),0)
            derived=w.reconstruct(self.a,self.b,rates)
            self.assertTrue(all(torch.equal(v,derived.state_dict()[k])for k,v in parent.state_dict().items()))
            with torch.no_grad():torch.testing.assert_close(parent(self.x),mix(self.x),rtol=3e-5,atol=2e-6)
        self.assertTrue(all(torch.equal(x,before[k])for k,x in self.a.state_dict().items()))
    def test_zero_and_tiny_scale_do_not_hide_changed_channel(self):
        with torch.no_grad():
            bn=next(iter(w.pair(self.a).values()))[1]
            bn.weight.copy_(torch.tensor([0.,-1.e-10,.7]))
            mix=w.construct(self.a,self.b,.35)
            params=w.gates(mix)
            child=w.reconstruct(self.a,self.b,params)
            self.assertTrue(torch.isfinite(child(self.x)).all())
            torch.testing.assert_close(mix(self.x),child(self.x),rtol=3e-5,atol=3e-6)
            self.assertEqual(float(bn.weight[0]),0.)
    def test_per_output_fraction_gradient_only(self):
        mix=w.construct(self.a,self.b,.4)
        active=[(k,v)for k,v in mix.named_parameters()if v.requires_grad]
        self.assertTrue(active and all(k.endswith('.alpha')for k,_ in active))
        mix(self.x).square().mean().backward()
        self.assertTrue(all(t.grad is not None and bool(torch.isfinite(t.grad).all())for _,t in active))
        self.assertTrue(all(k.grad is None for k in self.a.parameters()))
    def test_invalid_plans_fail_before_returning_a_model(self):
        mix=w.construct(self.a,self.b,.5)
        for t in (float('nan'),float('inf'),-.00001,1.001):
            z=w.gates(mix)
            z['read'][1]=t
            with self.assertRaises(ValueError):w.reconstruct(self.a,self.b,z)
        z=w.gates(mix);z['read']=z['read'][:-1]
        with self.assertRaises(ValueError):w.reconstruct(self.a,self.b,z)
        z.pop('read')
        with self.assertRaises(ValueError):w.reconstruct(self.a,self.b,z)
        with self.assertRaises(ValueError):w.construct(self.a,self.b.train(),.5)
    def test_different_widths_blocked(self):
        with self.assertRaises(ValueError):w.construct(self.a,w.fit.Paper((4,4,5,6)).eval(),.5)

if __name__=='__main__':unittest.main()
