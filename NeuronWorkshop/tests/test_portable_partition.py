"""The model's own history should remember the examples that informed an edit."""
import tempfile,unittest
from pathlib import Path

import numpy as np
from workshop_core import Project,evaluate
from workshop_core.archive import ArchiveProject
from workshop_core.branch import export_branch
from workshop_core.campaign import Campaign
from workshop_core.common import WorkshopError
from workshop_core.partition import training_keys,reserved,from_panel
from workshop_core.runners import Sequential
from workshop_core.teacher import stage_readout


class Provenance(unittest.TestCase):
    def setUp(self):
        folder=tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root=p=Path(folder.name)
        np.savez(p/"m.npz",w=np.array([[1.,0.],[0.,1.]],np.float32))
        self.j=Project(p/"m.npz",p/"history")
        self.runner=Sequential([dict(weight="w")])
        self.edits=[dict(op="scale",target="w",scale=.5)]
    @staticmethod
    def panel(x,split="test"):
        return dict(split=split,cases=[dict(id="x",input=x,accept=[1])])

    def test_trained_head_parent_alias_and_clone(self):
        rev=stage_readout(self.j,"w",np.eye(2),[1,1],source_inputs=["café  land","other"])["revision"]
        self.assertEqual(len(reserved(self.j.ledger,rev)["exclude"]),4)
        with self.assertRaisesRegex(WorkshopError,"overlaps"):
            evaluate(self.j,rev,self.panel([1,0]),self.runner)
        with self.assertRaisesRegex(WorkshopError,"overlaps"):
            evaluate(self.j,rev,self.panel("cafe\u0301 land"),None)
        child=self.j.stage(dict(edits=self.edits),parent=rev)
        copy=self.root/"friend"
        export_branch(self.j.ledger,child,copy)
        other=Project(self.root/"m.npz",copy)
        self.assertEqual(other.ledger.list()[-1]["reserved"],4)
        self.assertTrue(evaluate(other,child,self.panel([5,0]),self.runner)["summary"]["eligible"])
        with self.assertRaisesRegex(WorkshopError,"overlaps"):
            evaluate(other,child,self.panel([0,1]),self.runner)
        with self.assertRaisesRegex(WorkshopError,"overlaps"):
            Campaign(other,self.root/"camp",dict(groups=[dict(name="replay",edits=self.edits)]),
                     self.panel([0,1],"validation"),self.runner,parent=child)
        sibling=self.j.stage(dict(edits=self.edits))
        self.assertEqual(reserved(self.j.ledger,sibling)["exclude"],[])

    def test_direct_test_after_search(self):
        c=Campaign(self.j,self.root/"camp",dict(groups=[dict(name="single",edits=self.edits)]),
                   self.panel([1,0],"validation"),self.runner)
        c.run(1)
        rev=self.j.ledger.list()[0]["id"]
        with self.assertRaisesRegex(WorkshopError,"overlaps"):
            evaluate(self.j,rev,self.panel([1.,0.]),self.runner)

    def test_archive_declared_inputs(self):
        (self.root/"a.test").write_bytes(b"one")
        (self.root/"b.test").write_bytes(b"two")
        j=ArchiveProject(self.root/"a.test",self.root/"external")
        info=from_panel(self.panel("a  b","train"))
        rev=j.stage(self.root/"b.test",**info)
        self.assertEqual(j.ledger.list()[0]["reserved"],1)
        with self.assertRaisesRegex(WorkshopError,"overlaps"):
            evaluate(j,rev,self.panel("a b"),None)
        with self.assertRaises(WorkshopError):from_panel(self.panel("a"))
        with self.assertRaises(WorkshopError):j.stage(self.root/"b.test",exclude=["foo"])
        with self.assertRaises(WorkshopError):
            j.stage(self.root/"b.test",exclude=training_keys(["q"]),validation=training_keys(["q"]))
        with self.assertRaises(WorkshopError):training_keys("one")
