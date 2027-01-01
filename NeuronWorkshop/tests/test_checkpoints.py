"""The archive reader must fail closed and never publish an incomplete restore."""
from pathlib import Path
import hashlib
import random
import tempfile
import unittest
import zlib

from workshop_core import checkpoints as c

class Collections(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.source=self.root/"run"
        self.source.mkdir()
        self.archive=self.root/"models.nwcp"
        self.dest=self.root/"restored"

    def test_related_files(self):
        raw=random.Random(72).randbytes(c.BLOCK*2+29)
        for name,b in [("a.bin",raw),("b.bin",b"next"+raw[4:]),("empty.bin",b"")]:
            (self.source/name).write_bytes(b)
        (self.source/"empty folder").mkdir()
        stat=c.pack(self.source,self.archive)
        self.assertGreater(stat["reused"],0)
        self.assertGreater(stat["deltas"],0)
        self.assertEqual(c.verify(self.archive),stat)
        self.assertEqual(c.restore(self.archive,self.dest),stat)
        for f in self.source.iterdir():
            if f.is_file():
                self.assertEqual(f.read_bytes(),(self.dest/f.name).read_bytes())
            else:
                self.assertTrue((self.dest/f.name).is_dir())
        with self.assertRaises((ValueError,OSError)):
            c.restore(self.archive,self.dest)
        with self.assertRaises((ValueError,OSError)):
            c.pack(self.source,self.archive)

    def test_corrupt_or_unsafe(self):
        file=self.source/"sample"
        file.write_bytes(b"test data"*20000)
        c.pack(file,self.archive)
        data=self.archive.read_bytes()
        with self.archive.open("rb") as reader:
            index=c._read_index(reader)
        index["files"]["../escape"]=index["files"].pop("sample")
        meta=c.canonical(index)
        length=c.TAIL.unpack(data[-c.TAIL.size:])[0]
        unsafe=data[:-c.TAIL.size-length]+meta+c.TAIL.pack(len(meta),hashlib.sha256(meta).digest())
        for broken in (data[:-20],unsafe,data[:20]+bytes([data[20]^1])+data[21:]):
            self.archive.write_bytes(broken)
            with self.assertRaises((ValueError,OSError,zlib.error)):
                c.restore(self.archive,self.dest)
            self.assertFalse(self.dest.exists())
            self.assertFalse((self.root/"escape").exists())


    def test_automatic_collection(self):
        f=self.source/"latest.bin"
        f.write_bytes(b"checkpoint"*100)
        stat=c.collect(self.source)
        a=Path(stat.pop("archive"))
        self.assertEqual(a.parent,self.root)
        self.assertEqual(a.suffix,".nwcp")
        self.assertEqual(stat,c.restore(a,self.dest))
        self.assertEqual(f.read_bytes(),(self.dest/f.name).read_bytes())
        with self.assertRaises((OSError,ValueError)):
            c.collect(self.source,a)
        with self.assertRaises((OSError,ValueError)):
            c.collect(self.source,self.source/"bad")

    def test_collector_manifest(self):
        f=self.source/"v6.onnx"
        f.write_bytes(b"checkpoint")
        stat=c.collect(self.source,self.archive,roles={f.name:"ocr.onnx"})
        self.assertTrue(stat["verified"])
        c.restore(self.archive,self.dest)
        self.assertEqual(f.read_bytes(),(self.dest/"ocr.onnx").read_bytes())
        self.assertIn(hashlib.sha256(f.read_bytes()).hexdigest(),(self.dest/"sources.json").read_text("utf-8"))

if __name__=="__main__":
    unittest.main()
