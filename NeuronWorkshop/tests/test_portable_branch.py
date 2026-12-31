import tempfile
import unittest
from pathlib import Path
import json
import numpy as np
from workshop_core import Project,ArchiveProject
from workshop_core.branch import export_branch
from workshop_core.history import undo,verify_bake
from workshop_core.common import WorkshopError
from workshop_core.archive import undo_archive


class Transfers(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.d=Path(t.name)
        np.savez(self.d/"net.npz",weights=np.ones(5,np.float32))
        self.j=Project(self.d/"net.npz",self.d/"source")
        def edit(i):
            return dict(edits=[dict(target="weights",op="add",slice=[i],value=2)])
        self.a=self.j.stage(edit(1))
        self.b=self.j.stage(edit(3),parent=self.a)
        self.c=self.j.stage(edit(2),parent=self.a)

    def test_relocate_and_restore_intermediate(self):
        data=export_branch(self.j.root,self.b,self.d/"transfer")
        self.assertEqual(data["ancestors"],1)
        self.assertEqual(data["files"],5)
        self.assertFalse((self.d/"transfer/revisions"/self.c).exists())
        (self.d/"net.npz").rename(self.d/"new name.npz")
        (self.d/"source").rename(self.d/"old")
        dest=Project(self.d/"new name.npz",self.d/"transfer",create=False)
        dest.bake(self.b,self.d/"final",weights_only=True)
        (self.d/"new name.npz").unlink()
        report=undo(self.d/"final",dest.root,self.d/"back",to=self.a)
        self.assertEqual(report["restored"],self.a)
        with np.load(self.d/"back/model/new name.npz")as a:
            np.testing.assert_array_equal(a["weights"],[1,3,1,1,1])
        with self.assertRaisesRegex(WorkshopError,"ancestor"):
            undo(self.d/"final",dest.root,self.d/"other",to=self.c)

    def test_no_unaccounted_files(self):
        def changed(path):
            path.with_name("supplement.txt").write_text("extra")
            return True
        with self.assertRaisesRegex(WorkshopError,"Unrecorded"):
            self.j.bake(self.b,self.d/"hidden",weights_only=True,replay=changed)
        self.assertFalse((self.d/"hidden").exists())
        self.j.bake(self.b,self.d/"clean",weights_only=True)
        path=self.d/"clean/receipt.json"
        doc=json.loads(path.read_bytes())
        for changes in [dict(status="graded"),dict(evidence="a"*64),
                        dict(runtime_replay=1),dict(lineage=[self.c]),dict(lineage=[self.a,self.a,self.b])]:
            path.write_text(json.dumps(doc|changes))
            with self.assertRaises(WorkshopError):
                verify_bake(self.d/"clean")
        path.write_text(json.dumps(doc))
        verify_bake(self.d/"clean")

    def test_opaque_branch_copy(self):
        f=self.d/"one.opaque"
        g=self.d/"two.opaque"
        h=self.d/"three.opaque"
        f.write_bytes(b"base")
        g.write_bytes(b"different")
        h.write_bytes(b"three")
        j=ArchiveProject(f,self.d/"log")
        a=j.stage(g)
        b=j.stage(h,parent=a)
        export_branch(j.ledger,b,self.d/"moved")
        g.unlink()
        h.unlink()
        new=ArchiveProject(f,self.d/"moved")
        new.bake(b,self.d/"done",weights_only=True)
        f.unlink()
        undo_archive(self.d/"done",self.d/"moved",self.d/"original")
        self.assertEqual((self.d/"original/model/one.opaque").read_bytes(),b"base")
