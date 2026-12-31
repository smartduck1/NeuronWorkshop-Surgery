"""Operators select external code. Array handoff and native replay are independently checked."""
from pathlib import Path
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
import numpy as np

from workshop_core.common import WorkshopError
from workshop_core.exchange import executable_codec,write_map,read_map,mirror

class ExchangeTests(unittest.TestCase):
    def setUp(self):
        d=tempfile.TemporaryDirectory(prefix="portable experiment ")
        self.addCleanup(d.cleanup)
        self.root=Path(d.name)
        self.source=Path(__file__).resolve().parents[1]
        self.examples=self.source/"examples"

    def test_varied_shapes_exchange(self):
        items={"a/b":np.array(7,dtype="i4"),"value~":np.arange(33,dtype="f2").reshape(3,11),
               "empty":np.zeros((0,2),"f4"),"enabled":np.array([True,False])}
        write_map(self.root,items)
        copy=read_map(self.root)
        for name,array in items.items():
            self.assertEqual(copy[name].shape,array.shape)
            self.assertEqual(copy[name].dtype,array.dtype)
            np.testing.assert_array_equal(copy[name],array)

    def test_refuse_bad_codec_identity(self):
        adapter=executable_codec("probe-1",[sys.executable,"-I","-c",
            "import json;print(json.dumps(dict(protocol='workshop.codec.v1',request_id='old',ok=True)))"])
        with self.assertRaisesRegex(WorkshopError,"acknowledge"):
            adapter.read(self.examples/"linear.model")

    def test_reader_cannot_change_saved_input(self):
        bad=self.root/"bad.py"
        bad.write_text("""import sys,json,pathlib
r=json.load(sys.stdin)
pathlib.Path(r['model']).write_text('scratch')
d=pathlib.Path(r['directory'])
(d/'arrays.bin').write_bytes(b'0'*8)
(d/'arrays.wsp.json').write_text(json.dumps(dict(format='workshop.binary.v1',tensors=dict(x=dict(shape=[1],dtype='F64',file='arrays.bin',offset=0)))))
print(json.dumps(dict(protocol=r['protocol'],request_id=r['request_id'],ok=True)))
""")
        real=self.root/"real.model"
        real.write_bytes(b"original")
        with self.assertRaisesRegex(WorkshopError,"altered"):
            mirror(real,self.root/"p","unreliable",[sys.executable,"-I",str(bad)])
        self.assertEqual(real.read_bytes(),b"original")
        self.assertFalse((self.root/"p").exists())

    @unittest.skipUnless(shutil.which("node"),"Node.js external runtime")
    def test_cli_native_to_array_to_native(self):
        def cli(*args):
            r=subprocess.run([sys.executable,"-B",str(self.source/"workshop.py"),*map(str,args)],
                             cwd=self.root,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=180)
            self.assertEqual(r.returncode,0,r.stderr[-1500:])
            return json.loads(r.stdout)
        base=self.root/"linear.model"
        original=(self.examples/base.name).read_bytes()
        base.write_bytes(original)
        cmd=["node",str(self.examples/"native_codec.mjs")]
        codec=["--name","linear-v1","--codec",*cmd]
        opened=cli("mirror",base,"experiment",*codec)
        self.assertEqual(opened["weights"],2)
        rev=cli("stage",opened["model"],opened["history"],self.examples/"linear-edit.json")["revision"]
        linked=cli("mirror",base,"experiment","--revision",rev[:16],*codec)
        native=linked["native_revision"]
        run=[base,linked["native_history"],native]
        report=cli("evaluate",*run,self.examples/"linear-test.json","results.json","--process",*cmd)
        self.assertEqual(report["gains"],["edge"])
        self.assertEqual(report["losses"],[])
        receipt=cli("bake",*run,"baked","--evidence","results.json","--process",*cmd)
        self.assertTrue(receipt["runtime_replay"])
        result=json.loads(next((self.root/"baked").rglob(base.name)).read_bytes())
        self.assertEqual(result["kernel"][-1][-1],1.5)
        self.assertEqual(result["labels"],["inside","outside"])
        self.assertEqual(base.read_bytes(),original)
        base.unlink()
        cli("undo","baked",linked["native_history"],"original")
        self.assertEqual(next((self.root/"original").rglob(base.name)).read_bytes(),original)
