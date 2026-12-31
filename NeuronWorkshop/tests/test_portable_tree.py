import tempfile
import unittest
import importlib.util
from pathlib import Path
import numpy as np

from workshop_core import Project
from workshop_core.common import WorkshopError
from workshop_core.tree import flatten,save_tree,load_tree,stage_tree


class Trees(unittest.TestCase):
    def setUp(self):
        f=tempfile.TemporaryDirectory()
        self.addCleanup(f.cleanup)
        self.d=Path(f.name)
        self.state={"x/y":[np.arange(12,dtype="f4").reshape(3,4),np.ones(3,dtype="f2")],
                    "x":{"y":(np.zeros((),dtype=np.int64),np.array(True))}}
        path=save_tree(self.state,self.d/"inputs")
        self.j=Project(path,self.d/"history")

    def test_nested_arrays_and_dtypes(self):
        out=load_tree(self.state,self.j)
        self.assertIsInstance(out["x"]["y"],tuple)
        self.assertEqual(set(flatten(out)),{"x~1y/0","x~1y/1","x/y/0","x/y/1"})
        out["x/y"][0][1,2]=8.5
        self.assertEqual(self.state["x/y"][0][1,2],6.)
        revision=stage_tree(self.j,out)
        other=load_tree(self.state,self.j,revision=revision)
        self.assertEqual(other["x/y"][0][1,2],8.5)
        self.j.bake(revision,self.d/"baked",weights_only=True)
        loaded=load_tree(self.state,self.d/"baked/model/state.safetensors")
        np.testing.assert_array_equal(loaded["x/y"][0],out["x/y"][0])
        self.assertEqual(loaded["x"]["y"][0].dtype,np.dtype("int64"))
        wrong=dict(self.state)
        wrong["x/y"]=tuple(wrong["x/y"])
        with self.assertRaisesRegex(WorkshopError,"structure"):
            load_tree(wrong,self.j)
        with self.assertRaisesRegex(WorkshopError,"Reconstruction"):
            load_tree(self.state,self.j,restore=lambda k,r,x:x*0.)

    def test_frozen_field_and_shape(self):
        out=load_tree(self.state,self.j)
        out["x"]["y"][0][()]=42
        with self.assertRaisesRegex(WorkshopError,"Cannot edit"):
            stage_tree(self.j,out)
        out["x/y"][0]=np.zeros((4,3),"f4")
        with self.assertRaisesRegex(WorkshopError,"mismatch"):
            stage_tree(self.j,out)
        self.assertEqual(self.j.ledger.list(),[])

    @unittest.skipUnless(importlib.util.find_spec("torch"),"Torch")
    def test_torch_bfloat_native(self):
        import torch
        import safetensors.torch
        net=torch.nn.Linear(3,4,bias=True).bfloat16().eval()
        state=net.state_dict()
        saved=save_tree(state,self.d/"bf")
        j=Project(saved,self.d/"fork")
        rev=j.stage(dict(edits=[dict(target="weight",op="set",slice=[0,1],value=7.5)]))
        fresh=load_tree(state,j,revision=rev)
        self.assertEqual(fresh["weight"].dtype,torch.bfloat16)
        self.assertEqual(fresh["weight"][0,1].item(),7.5)
        j.bake(rev,self.d/"finish",weights_only=True)
        official=safetensors.torch.load_file(str(self.d/"finish/model/state.safetensors"))
        self.assertTrue(torch.equal(fresh["weight"],official["weight"]))

    @unittest.skipUnless(importlib.util.find_spec("flax"),"Flax")
    def test_flax_cpu_new_native_tree(self):
        import jax
        import jax.numpy as jnp
        import flax.linen as nn
        from flax.core import freeze,unfreeze,FrozenDict
        class Model(nn.Module):
            @nn.compact
            def __call__(self,x):
                x=nn.Dense(9,name="recode")(x)
                return nn.Dense(3,name="compute")(nn.silu(x))
        model=Model()
        x=jnp.asarray(np.random.default_rng(3).normal(size=(13,5)),dtype=jnp.float32)
        original=freeze(model.init(jax.random.key(197),x))
        base=model.apply(original,x)
        path=save_tree(original,self.d/"flax")
        j=Project(path,self.d/"flax-log")
        state=unfreeze(original)
        w=state["params"]["compute"]["kernel"]
        state["params"]["compute"]["kernel"]=w.at[1,2].add(.75)
        changed=freeze(state)
        rev=stage_tree(j,changed)
        self.assertEqual(j.compare("base",rev)["tensors"][0]["name"],"params/compute/kernel")
        j.bake(rev,self.d/"baked",weights_only=True)
        fresh=load_tree(original,self.d/"baked/model/state.safetensors")
        self.assertIsInstance(fresh,FrozenDict)
        actual=model.apply(fresh,x)
        np.testing.assert_array_equal(actual,model.apply(changed,x))
        np.testing.assert_array_equal(base,model.apply(original,x))
        np.testing.assert_array_equal(base[:,:2],actual[:,:2])
        self.assertFalse(np.array_equal(base[:,2],actual[:,2]))
