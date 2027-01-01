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

if __name__=="__main__":
    unittest.main()
