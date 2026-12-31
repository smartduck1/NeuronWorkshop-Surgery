"""Compatibility checks must use scratch models and reject inconclusive results."""

from __future__ import annotations

import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from workshop_core import trial
from workshop_core.common import digest
from workshop_core.runners import Sequential
from workshop_core.studio import Studio
from wsp_tools.wsp_live_surgery import LiveChain


class Trials(TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name)
        self.scratch = self.root / "scratch"
        self.scratch.mkdir()
        self.base = self.root / "own weights.npz"
        np.savez(
            self.base,
            readout=np.eye(4, dtype="f"),
            first=np.arange(18, dtype="f2"),
            second=np.zeros(3, dtype="f2"),
            count=np.array(3, dtype="i8"),
        )
        self.before = self.base.read_bytes()
        self.inputs = dict(inputs=np.eye(4).tolist(), batch_size=2, repeats=2)

    def tearDown(self):
        self.assertEqual(self.base.read_bytes(), self.before)
        self.assertEqual(list(self.scratch.iterdir()), [])

    def test_plan_and_run(self):
        x = LiveChain.check_model(self.base)
        self.assertEqual(x["tensors"], 4)
        self.assertEqual(x["locked"], 1)
        self.assertIsNone(x["passed"])
        self.assertFalse(x["executed"])
        self.assertEqual(len(x["probes"]), 2)
        self.assertTrue(all(r["stored"] for r in x["probes"]))
        actual = LiveChain.check_model(self.base, execute=True, scratch=self.scratch)
        self.assertEqual(actual["probes"], x["probes"])
        self.assertEqual(actual["verified_changes"], 2)
        self.assertTrue(
            actual["exact_files"] and actual["passed"] and actual["input_unchanged"]
        )
        self.assertIsNone(actual["native_check"])
        self.assertFalse(actual["graded"])

    def test_real_loader_order_and_scratch(self):
        reader = Sequential([dict(weight="readout")])
        paths = []

        def observed(path, request):
            path = Path(path).absolute()
            self.assertTrue(path.is_relative_to(self.scratch.absolute()))
            paths.append((path, request["items"][0]["id"]))
            return reader(path, request)

        observed.identity = reader.identity
        result = trial.run(
            self.base,
            names=["readout"],
            runner=observed,
            inputs=self.inputs,
            scratch=self.scratch,
        )
        self.assertTrue(result["passed"])
        x = result["native_check"]
        self.assertEqual(
            (x["incomplete"], x["unstable"], x["different_first_pass"]), (0, 0, 1)
        )
        self.assertEqual([i for p, i in paths], ["0", "3", "0", "3"])
        self.assertEqual(len({p for p, i in paths}), 2)
        self.assertFalse(any(p.exists() for p, i in paths))

    def test_partial_and_inconsistent(self):
        def callback(path, request):
            rows = [
                dict(
                    id=item["id"],
                    stop="length" if item["id"] == "2" else "stop",
                    answer=request["repeat"],
                )
                for item in request["items"]
            ]
            return dict(
                protocol="workshop.responses.v1", request=digest(request), rows=rows
            )

        callback.identity = "simulated-runtime"
        result = trial.run(
            self.base,
            names=["readout"],
            runner=callback,
            inputs=self.inputs,
            scratch=self.scratch,
        )
        self.assertFalse(result["passed"])
        self.assertTrue(result["exact_files"])
        self.assertEqual(result["native_check"]["unstable"], 4)
        self.assertEqual(result["native_check"]["incomplete"], 1)

    def test_refuse_mutation_and_wrong_pin(self):
        reader = Sequential([dict(weight="readout")])

        def drift(path, request):
            result = reader(path, request)
            if request["repeat"] == 1:
                with Path(path).open("ab") as f:
                    f.write(b"_")
            return result

        drift.identity = reader.identity
        with self.assertRaisesRegex(ValueError, "modified"):
            trial.run(self.base, scratch=self.scratch, runner=drift, inputs=self.inputs)
        with self.assertRaisesRegex(ValueError, "base changed"):
            trial.run(self.base, scratch=self.scratch, expect="wrong")

    def test_skipped_and_invalid(self):
        model = self.root / "compressed.npz"
        np.savez_compressed(
            model, tiny=np.array(1.0, dtype="f2"), big=np.zeros(512, dtype="f")
        )
        x = trial.run(model, max_bytes=64, scratch=self.scratch)
        self.assertEqual(len(x["skipped"]), 1)
        self.assertEqual(x["verified_changes"], 1)
        self.assertFalse(x["passed"])
        self.assertTrue(x["executed"])
        result = trial.run(model, names=["big"], max_bytes=64, scratch=self.scratch)
        self.assertFalse(result["executed"])
        self.assertFalse(result["passed"])
        for names in (["missing"], [], ["readout", "readout"], ["count"]):
            with self.assertRaises(ValueError):
                trial.plan(self.base, names=names)
        with self.assertRaises(ValueError):
            trial.run(self.base, inputs=self.inputs)
        with patch("workshop_core.trial.shutil.disk_usage") as usage:
            usage.return_value.free = 0
            with self.assertRaisesRegex(ValueError, "space"):
                trial.run(self.base, scratch=self.scratch)

    def test_studio_scratch_keeps_user_history_clean(self):
        ui = Studio(self.root / "ui")
        (ui.inputs / self.base.name).write_bytes(self.before)

        def call(action, **settings):
            return ui.run(dict(action=action, project="Demo", **settings))

        call("create", kind="tensor", model=self.base.name)
        a = call("open")
        info = call(
            "compatibility",
            run=True,
            inputs=self.inputs,
            runtime=dict(type="dense", layers=[{"weight": "readout"}]),
        )
        self.assertTrue(info["passed"])
        self.assertEqual(a["history"], call("open")["history"])
        self.assertFalse(any(ui.root.glob("nw-trial-*")))
        with self.assertRaises(ValueError):
            call("compatibility", scratch="outside")
