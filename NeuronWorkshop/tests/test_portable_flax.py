"""MessagePack tensors remain ordinary Flax weights after editing, including split arrays."""
import importlib.util
import tempfile
from pathlib import Path
import unittest
import numpy as np
from workshop_core import Project,open_model
from workshop_core.history import undo
from workshop_core.common import WorkshopError


class Data(unittest.TestCase):
    def setUp(self):
        d=tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir=Path(d.name)
        self.base=self.dir/"params.msgpack"
        self.dest=self.dir/"baked"
        self.history=self.dir/"journal"

    def test_base_reader_without_dependencies(self):
        # One explicitly constructed ext8 containing a one-element float array.
        b=b"\x81\xa1x\xc7\x12\x01\x93\x91\x01\xa7float32\xc4\x04"+np.array([7.],"<f4").tobytes()
        self.assertEqual(len(b[6:]),17)
        self.base.write_bytes(b[:4]+bytes([len(b[6:])])+b[5:])
        m=open_model(self.base)
        self.assertEqual(m.read("x")[0],7)
        for data in (b,b[:-1],b+b"\0",b"\x81\xc1",b"\xc4\xff"):
            self.base.write_bytes(data)
            with self.assertRaises(ValueError):open_model(self.base)

    @unittest.skipUnless(importlib.util.find_spec("msgpack"),"msgpack")
    def test_chunked_reader(self):
        import msgpack
        a=np.arange(6,dtype="f4")
        def leaf(x):
            return msgpack.ExtType(1,msgpack.packb((x.shape,x.dtype.name,x.tobytes())))
        record={"__msgpack_chunked_array__":True,"shape":{"0":2,"1":3},
                "chunks":{"1":leaf(a[2:]),"0":leaf(a[:2])}}
        raw=msgpack.packb({"info":"fixed","a/b":{"w":record},"metadata":[2,3.5,None,False]})
        self.base.write_bytes(raw)
        j=Project(self.base,self.history)
        self.assertEqual(j.model.info["chunked"],1)
        rev=j.stage(dict(edits=[dict(target="a~1b/w",op="scale",slice=[0,None],scale=2)]))
        j.bake(rev,self.dest,weights_only=True)
        np.testing.assert_array_equal(open_model(next(self.dest.rglob("*.msgpack"))).read("a~1b/w"),
                                      [[0.,2.,4.],[3.,4.,5.]])
        self.base.unlink()
        recovered=self.dir/"restored"
        result=undo(self.dest,self.history,recovered)
        self.assertTrue(result["exact_files"])
        self.assertEqual(next(recovered.rglob("*.msgpack")).read_bytes(),raw)

    @unittest.skipUnless(importlib.util.find_spec("flax"),"Flax")
    def test_native_roundtrip(self):
        from flax import serialization,linen as nn
        import jax.numpy as jnp
        import jax
        model=nn.Dense(3)
        x=jnp.arange(36,dtype=jnp.float32).reshape(4,9)
        variables=model.init(jax.random.key(18),x)
        data=dict(model=variables,old=jnp.array([2.5,6],dtype=jnp.bfloat16),n=np.int64(9))
        raw=serialization.to_bytes(data)
        self.base.write_bytes(raw)
        j=Project(self.base,self.history)
        self.assertEqual(j.model.slot("old").kind,"BF16")
        rev=j.stage(dict(edits=[dict(target="model/params/bias",op="add",value=[1,0,-2]),
                               dict(target="old",op="add",slice=[1],value=.5)]))
        j.bake(rev,self.dest,weights_only=True)
        fresh=serialization.from_bytes(data,next(self.dest.rglob("*.msgpack")).read_bytes())
        y=model.apply(fresh["model"],x)
        np.testing.assert_allclose(y,model.apply(variables,x)+jnp.array([1,0,-2]),atol=1e-5)
        self.assertEqual(float(fresh["old"][1]),6.5)
        self.assertEqual(fresh["n"],9)
