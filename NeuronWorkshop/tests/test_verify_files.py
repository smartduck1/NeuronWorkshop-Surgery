from pathlib import Path
import hashlib, tempfile, unittest
from workshop import verify_files


class Package(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.p = Path(d.name)
        self.h = hashlib.sha256(b"hello").hexdigest()
        names = [
            "workshop.py",
            "README.md",
            "requirements.txt",
            "START HERE.html",
            "neuronkit/__init__.py",
            "wsp_tools/wsp_live_surgery.py",
        ]
        for key in names:
            f = self.p / key
            f.parent.mkdir(exist_ok=True)
            f.write_bytes(b"hello")
        self.file = self.p / "SHA256SUMS"
        self.good = "".join(self.h + "  " + key + "\n" for key in names)
        self.file.write_text(self.good)

    def test_clean_and_private_runs(self):
        self.assertEqual(verify_files(self.p, strict=True), 6)
        (self.p / "more").write_bytes(b"x")
        self.assertEqual(verify_files(self.p), 6)
        with self.assertRaises(ValueError):
            verify_files(self.p, strict=True)

    def test_wrong_and_repeated(self):
        for text in [
            "",
            self.good.splitlines()[0],
            self.good + self.good,
            self.good.replace("hello", "").replace("  README.md", "  ../README.md"),
            self.good + "broken",
            self.good + self.h + "  readme.md",
            self.good + self.h + "  /file.md",
        ]:
            self.file.write_text(text)
            with self.assertRaises(ValueError):
                verify_files(self.p)

    def test_actual_corruption(self):
        (self.p / "README.md").write_bytes(b"Hello")
        with self.assertRaises(ValueError):
            verify_files(self.p)
