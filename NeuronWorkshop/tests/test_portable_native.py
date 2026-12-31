from pathlib import Path
import tempfile
import json
import unittest
import importlib.util
import numpy as np

from workshop_core.native import Codec,NativeFlow
from workshop_core.archive import undo_archive
from workshop_core.common import WorkshopError


def read(path):
    return {"w":np.asarray(json.loads(path.read_bytes())["data"],dtype="f4")}

def write(path,tree):
    path.write_text(json.dumps({"data":tree["w"].tolist()}))


class NativeTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.src=self.root/"model.txt"
        self.src.write_text('{"data": [1, 2]}\n')
        self.original=self.src.read_bytes()
        self.plan=dict(edits=[dict(target="w",op="add",value=1,broadcast=True)])
        self.codec=Codec("plain",read,write)

    def test_multi_revision_reversal(self):
        first=NativeFlow(self.src,self.root/"flow",self.codec)
        one=first.tensors.stage(self.plan)
        two=first.tensors.stage(self.plan,parent=one)
        ref=first.link(two)
        branch=first.native.ledger.path(ref)
        self.assertEqual(len(branch),2)
        again=NativeFlow(self.src,self.root/"flow",self.codec,create=False)
        self.assertEqual(again.link(two),ref)
        again.bake(two,self.root/"bake",weights_only=True)
        self.assertEqual(self.original,self.src.read_bytes())
        self.src.unlink()
        undo_archive(self.root/"bake",again.native.root,self.root/"middle",to=branch[0][0])
        undo_archive(self.root/"bake",again.native.root,self.root/"back")
        self.assertEqual(self.original,(self.root/"back"/"model"/self.src.name).read_bytes())
        for out,expected in (("bake",[3,4]),("middle",[2,3])):
            np.testing.assert_array_equal(read(self.root/out/"model"/self.src.name)["w"],expected)

    def test_ignored_tensor_and_bad_writer(self):
        def bad(path,tree):
            write(path,dict(w=tree["w"]+2))
        j=NativeFlow(self.src,self.root/"bad",Codec("bad",read,bad))
        revision=j.tensors.stage(self.plan)
        with self.assertRaisesRegex(WorkshopError,"ignored tensor"):
            j.bake(revision,self.root/"export",weights_only=True)
        self.assertFalse((self.root/"export").exists())
        self.assertFalse(j.native.ledger.list())
        self.assertEqual(self.src.read_bytes(),self.original)

    def test_misbehaving_reader_only_touches_a_copy(self):
        def bad(path):
            values=read(path)
            path.write_text("{}")
            return values
        with self.assertRaisesRegex(WorkshopError,"reader altered"):
            NativeFlow(self.src,self.root/"bad",Codec("bad",bad,write))
        self.assertFalse((self.root/"bad").exists())
        self.assertEqual(self.src.read_bytes(),self.original)

    def test_reopen_wrong_mapping(self):
        NativeFlow(self.src,self.root/"flow",self.codec)
        with self.assertRaises(WorkshopError):
            NativeFlow(self.src,self.root/"flow",Codec("other",read,write))
        with self.assertRaisesRegex(WorkshopError,"ignored tensor"):
            NativeFlow(self.src,self.root/"flow",Codec("plain",lambda p:{"w":np.zeros(2,"f4")},write))

    @unittest.skipUnless(importlib.util.find_spec("flax"),"requires Flax")
    def test_native_flax_module(self):
        from flax import linen as nn,serialization
        import jax
        import jax.numpy as jnp
        model=nn.Dense(features=4)
        x=jnp.array([[1.,2.,1.]],dtype=jnp.float32)
        params=model.init(jax.random.PRNGKey(41),x)
        p=self.root/"weights.msgpack"
        p.write_bytes(serialization.to_bytes(params))
        def parse(path):return serialization.from_bytes(params,path.read_bytes())
        def emit(path,values):path.write_bytes(serialization.to_bytes(values))
        j=NativeFlow(p,self.root/"flow",Codec("flax.msgpack",parse,emit))
        rev=j.tensors.stage(dict(edits=[dict(target="params/kernel",slice=[1,2],op="add",value=.5)]))
        j.bake(rev,self.root/"finished",weights_only=True)
        candidate=parse(self.root/"finished"/"model"/p.name)
        result=model.apply(candidate,x)
        np.testing.assert_allclose(result-model.apply(params,x),[[0.,0.,1.,0.]],atol=1e-6)
        undo_archive(self.root/"finished",j.native.root,self.root/"restored")
        self.assertEqual(p.read_bytes(),(self.root/"restored"/"model"/p.name).read_bytes())
