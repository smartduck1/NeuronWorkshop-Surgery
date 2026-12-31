"""Replay a library example in a temporary verified copy with no user project attached."""

from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import unittest

from .common import hashfile, json_new, load, require, as_int
from .workbench import _library, ROOT


def _select(name):
    data = _library()
    require(type(name) is str and name and data, "Supply a Workshop library name")
    row = next(
        (r for r in data["modules"] if name == r["name"] or name == r["alias"]), None
    )
    require(row is not None, "No exact match. Look up the module in the Tool library.")
    test = row["example_id"]
    require(test and test in data["examples"], "No recorded example in this build")
    file = data["examples"][test]
    require(
        re.fullmatch(r"test_\w+\.[a-zA-Z_]\w*\.test\w*", test)
        and file["path"] == "tests/" + test.split(".")[0] + ".py",
        "Invalid sample ID",
    )
    return row, file


def describe(module):
    """Return the exact test class, method and target, requiring no extra dependencies."""
    row, file = _select(module)
    return dict(
        module=row["name"],
        target=row["via"] or row["name"],
        test=row["example_id"],
        code=file["code"],
        path=file["path"],
        line=file["line"],
        sha256=file["sha256"],
        label=row["status"],
    )


@contextmanager
def _measure(wanted):
    """Measure Python body entries during the test, excluding import and test discovery."""
    found = defaultdict(set)
    paths = {
        os.path.normcase(
            str(ROOT.joinpath(*module.split(".")).with_suffix(".py"))
        ): module
        for module in set(wanted)
    }

    def visit(code):
        if code.co_flags & 2 and code.co_name[0] != "<":
            key = paths.get(os.path.normcase(code.co_filename))
            if key:
                found[key].add(getattr(code, "co_qualname", code.co_name))

    mon = getattr(sys, "monitoring", None)
    if mon is not None and mon.get_tool(4) is None:

        def first(code, offset):
            visit(code)
            return mon.DISABLE

        mon.use_tool_id(4, "Workshop example replay")
        try:
            mon.register_callback(4, mon.events.PY_START, first)
            mon.set_events(4, mon.events.PY_START)
            yield found
        finally:
            mon.set_events(4, 0)
            mon.register_callback(4, mon.events.PY_START, None)
            mon.free_tool_id(4)
            mon.restart_events()
    else:
        earlier = sys.getprofile()

        def profile(frame, event, arg):
            if event == "call":
                visit(frame.f_code)

        try:
            sys.setprofile(profile)
            yield found
        finally:
            sys.setprofile(earlier)


def _check(test, modules):
    """Run a named packaged test once for every module pointing to the same example."""
    start = time.monotonic()
    row, file = _select(modules[0])
    require(
        row["example_id"] == test and hashfile(ROOT / file["path"]) == file["sha256"],
        "The example source changed. Rebuild the library from your installed files.",
    )
    expected = {}
    for module in modules:
        entry, _ = _select(module)
        require(entry["example_id"] == test, "Unexpected test mapping")
        expected[entry["name"]] = entry["via"] or entry["name"]
    output = {}
    try:
        suite = unittest.defaultTestLoader.loadTestsFromName(test)
        require(suite.countTestCases() == 1, "Expected exactly one example test")
        result = unittest.TestResult()
        with _measure(expected.values()) as coverage:
            suite.run(result)
        if result.errors or result.failures:
            text = (result.errors + result.failures)[0][1]
            status = (
                "dependency"
                if "ModuleNotFoundError:" in text or "ImportError:" in text
                else "failed"
            )
            message = "\n".join(text.rstrip().splitlines()[-8:])[-1800:]
        elif result.skipped:
            status, message = "skipped", str(result.skipped[0][1])[:280]
        elif (
            result.testsRun != 1
            or not result.wasSuccessful()
            or result.expectedFailures
            or result.unexpectedSuccesses
        ):
            status, message = "incomplete", "No complete passing example"
        else:
            status, message = "passed", ""
    except (Exception, SystemExit) as exc:
        status, message = "failed", type(exc).__name__ + " " + str(exc)[:480]
        coverage = {}
    for label, target in expected.items():
        entries = sorted(coverage.get(target, ()))
        state = status
        if status == "passed" and not entries:
            state = "unobserved"
        output[label] = dict(
            module=label,
            target=target,
            test=test,
            sha256=file["sha256"],
            status=state,
            methods=entries,
            seconds=round(time.monotonic() - start, 3),
            message=message
            or (
                "The test passed. No call in this module was observed."
                if state == "unobserved"
                else ""
            ),
        )
    return output


def _child():
    sys.path.insert(0, str(ROOT / "tests"))
    names = load(ROOT.parent / "requests.json")
    groups = defaultdict(list)
    for name in names:
        row, _ = _select(name)
        groups[row["example_id"]].append(name)
    dest = ROOT.parent / "observations"
    dest.mkdir()
    for i, (test, modules) in enumerate(groups.items()):
        json_new(dest / f"{i:04}.json", _check(test, modules))


def exercise(modules, *, timeout=600):
    """Replay known test cases using the current interpreter and the installed source only.

    The parent never starts a submitted program, test expression or user file.
    External runtime dependencies may be missing. An unavailable test does not pass.
    """
    from workshop import unpack

    require(
        not os.environ.get("NEURON_WORKSHOP_EXAMPLE_CHILD"),
        "Recursive example runs are disabled",
    )
    as_int(timeout, "timeout", 1, 86400)
    names = [modules] if type(modules) is str else modules
    require(
        type(names) is list and 1 <= len(names) <= 4096,
        "Choose one or more library modules",
    )
    full = list(dict.fromkeys(_select(k)[0]["name"] for k in names))
    with tempfile.TemporaryDirectory(prefix="workshop-example-") as path:
        root = Path(path)
        source = root / "example"
        unpack(source)
        json_new(root / "requests.json", full)
        env = os.environ.copy()
        for key in list(env):
            if key.startswith(("PYTHON", "NEURON_WORKSHOP", "WORKSHOP_")) or key in (
                "HF_TOKEN",
                "HUGGING_FACE_HUB_TOKEN",
            ):
                env.pop(key)
        env.update(
            NEURON_WORKSHOP_EXAMPLE_CHILD="1",
            HF_HUB_OFFLINE="1",
            HF_HUB_DISABLE_TELEMETRY="1",
            DO_NOT_TRACK="1",
            TRANSFORMERS_OFFLINE="1",
            KERAS_BACKEND="torch",
            CUDA_VISIBLE_DEVICES="",
            JAX_PLATFORMS="cpu",
            OMP_NUM_THREADS="2",
            OPENBLAS_NUM_THREADS="2",
            MKL_NUM_THREADS="2",
            TOKENIZERS_PARALLELISM="false",
            HF_HOME=str(root / "local"),
            MPLCONFIGDIR=str(root / "cache"),
        )
        code = "import sys,os;sys.path.insert(0,os.getcwd());from workshop_core.proof import _child;_child()"
        with (root / "log.txt").open("wb") as log:
            try:
                process = subprocess.run(
                    [sys.executable, "-I", "-B", "-X", "utf8", "-c", code],
                    cwd=source,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=timeout,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            except subprocess.TimeoutExpired as e:
                raise ValueError(
                    "The isolated example took too long. Use try-tool with a larger --timeout."
                ) from e
        if process.returncode:
            with (root / "log.txt").open("rb") as f:
                f.seek(max(0, (root / "log.txt").stat().st_size - 1200))
                summary = f.read().decode("utf8", "replace")
            raise ValueError("Example worker failed. " + summary)
        seen = {}
        for sample in sorted((root / "observations").glob("*.json")):
            seen.update(load(sample))
        require(set(seen) == set(full), "The example report was incomplete")
        return [seen[k] for k in full]
