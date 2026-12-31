"""Progress isolation, failure handling and deterministic ordered hashes."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import os
from pathlib import Path
from unittest.mock import patch
import tempfile
import unittest

from workshop_core import progress
from workshop_core.studio import Studio


class Disk(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.d=Path(t.name)
        self.source=self.d/"original"
        self.data=os.urandom(132635)
        self.source.write_bytes(self.data)
        self.rows=[(at,n,hashlib.sha256(self.data[at:at+n]).digest(),label)
                   for at,n,label in [(512,12341,"metadata"),(12853,110001,"weights"),(132600,35,"footer")]]
        for key,value in (("_CHUNK",4091),("_PARALLEL",1)):
            p=patch.object(progress,key,value)
            p.start()
            self.addCleanup(p.stop)

    def test_ordered_and_observed(self):
        for parallel in (False,True):
            events=[]
            with progress.observe(events.append):
                hashed=progress.fingerprint(self.source,sections=self.rows,threaded=parallel)
            self.assertEqual(hashed,hashlib.sha256(self.data).hexdigest())
            self.assertIsNone(events[-1])
            self.assertEqual(events[-2]["bytes"],len(self.data))
            self.assertEqual(events[0]["bytes"],0)
            self.assertTrue(all(a["bytes"]<b["bytes"]for a,b in zip(events,events[1:-1])))
            self.assertFalse(any("original"in str(e)for e in events))

    def test_rejection_and_exclusive_copy(self):
        events=[]
        with progress.observe(events.append):
            out=progress.copy_file(self.source,self.d/"other")
            self.assertEqual(out.read_bytes(),self.data)
            with self.assertRaises(FileExistsError):progress.copy_file(self.source,out)
            with self.assertRaises(ValueError):progress.fingerprint(out,sections=self.rows[::-1])
            content=bytearray(self.data)
            content[16021]^=2
            out.write_bytes(content)
            with self.assertRaisesRegex(ValueError,"weights checksum"):progress.fingerprint(out,sections=self.rows)
            self.assertIsNone(events[-1])
            self.assertEqual(progress.fingerprint(out),hashlib.sha256(content).hexdigest())

    def test_dashboard_isolation_and_nested_callbacks(self):
        studio=Studio(self.d/"dashboard")
        peer=Studio(self.d/"other")
        outer=[]
        held=[]
        def task(_):
            with progress.measure("Test",45)as tick:
                tick(13)
                held.append(studio.run({"action":"status"}))
                self.assertNotIn("transfer",peer.run({"action":"status"}))
                self.assertEqual(studio.run({"action":"status"})["transfer"]["bytes"],13)
                raise ValueError("invalidated")
        with patch.object(studio,"_run",side_effect=task),progress.observe(outer.append):
            with self.assertRaisesRegex(ValueError,"invalidated"):studio.run({"action":"inspect"})
            self.assertNotIn("transfer",studio.run({"action":"status"}))
            self.assertFalse(outer)
            with ThreadPoolExecutor(max_workers=2)as workers:
                for fut in [workers.submit(progress.fingerprint,self.source)for _ in range(2)]:fut.result()
            self.assertFalse(outer)
            progress.fingerprint(self.source)
            self.assertTrue(outer)
        self.assertEqual(held[0]["transfer"]["total"],45)

    def test_single_worker_preserves_section_integrity(self):
        for host in ("emscripten", "wasi"):
            with patch.object(progress.sys, "platform", host), patch.object(
                progress, "ThreadPoolExecutor", side_effect=AssertionError("Attempted to spawn a thread")
            ):
                expected = hashlib.sha256(self.data).hexdigest()
                self.assertEqual(progress.fingerprint(self.source, sections=self.rows), expected)
                wrong = [*self.rows[:-1], (132600, 35, bytes(32), "footer")]
                with self.assertRaisesRegex(ValueError, "footer checksum"):
                    progress.fingerprint(self.source, sections=wrong)

    def test_terminal_reports_on_selected_stream(self):
        t=io.StringIO()
        with patch.object(progress.time,"monotonic",side_effect=[1.,1.1,2.,3.,4.]),progress.terminal(t,enabled=True):
            with progress.measure("Checking",12)as report:
                report(6)
        self.assertIn("50.0%",t.getvalue())
