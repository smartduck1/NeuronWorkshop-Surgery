#!/usr/bin/env python3
"""8-Probe Real-World Code Stitching & Multi-Turn Project Continuation Benchmark (`eval_q4_stitch_project.py`).

Tests how well Qwen4-35B-A3B (or any local Strata model) actually stitches code across
multi-file projects and continues an evolving codebase across multiple turns:

  Single-Turn Code Stitching Probes (5):
    1. STITCH1_contract_adapter      — Stitch two untouched mismatched legacy modules (`legacy_ingest.py` -> `ledger_sink.py`)
                                       via a new `bridge.py` (Decimal exactness, batching, dedup, UTC ISO-8601, dead-letter).
    2. STITCH2_resume_half_built     — Continue a 60%-implemented `workflow_engine.py` wired to untouched `audit_log.py`
                                       (guards, before/after hooks, exception rollback safety, `rollback_last()`).
    3. STITCH3_multi_file_feature    — Add priority + dependency blocking + cycle detection across TWO coupled files
                                       (`store.py` + `service.py`) without breaking untouched `models.py` or legacy callers.
    4. STITCH4_surgical_refactor     — Upgrade `limiter.py` (sliding-window + per-client dynamic quota + burst carry-over)
                                       with 100% backward compatibility for untouched `gateway.py`.
    5. STITCH5_merge_branches        — Stitch two divergent branches of `config_loader.py` (Branch A: `${ENV:default}`
                                       interpolation + deep merge; Branch B: schema coercion + strict mode) into one file.

  True 3-Turn Stateful Project Continuation Chain (3):
    6. CONT_T1_base_repo             — Turn 1: Implement `mini_kv/engine.py` on top of untouched `mini_kv/storage.py` (`DiskWAL`).
    7. CONT_T2_transactions          — Turn 2 (builds on model's ACTUAL Turn-1 code + chat history!):
                                       Add atomic `begin()`/`commit()`/`rollback()` with read-your-own-writes isolation
                                       & WAL atomicity — must pass Turn-1 + Turn-2 tests!
    8. CONT_T3_ttl_and_compaction    — Turn 3 (builds on model's ACTUAL Turn-1+2 code + chat history!):
                                       Add per-key `ttl_s` (injectable clock) + `compact()` WAL rewrite without breaking
                                       transactions — must pass Turn-1 + Turn-2 + Turn-3 tests!

Every probe materializes a real multi-file Python package in a temp directory, enforces untouched
files read-only, runs real cross-file imports & assertions, and diagnoses exact failure modes.
"""

from pathlib import Path as _NPath
import sys as _ns
_home_nw=_NPath(__file__).resolve().parents[2]
_ns.path.insert(0,str(_home_nw/"NeuronWorkshop"))
from workshop_core import advanced as _nw
from workshop_core.terms import require_agreement as _agreement
_ns.path[:0]=[str(_home_nw/"History"),str(_home_nw/"History"/"wsp_tools")]
if __name__=="__main__":
    _nw.authorize()

import argparse
import ast
import importlib.machinery
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

WSP_DIR = os.path.dirname(os.path.abspath(__file__))
Q4_LEDGER = os.path.join(WSP_DIR, "q4_surgery_ledger")
if WSP_DIR not in sys.path:
    sys.path.insert(0, WSP_DIR)

from local_gpu_guard import SpeedGuard, ensure_clean_gpu
from wsp_live_port import detect_thought_divergence


# ---------------------------------------------------------------------------
# Streaming Chat Client (splits final `content` vs `reasoning_content` cleanly!)
# ---------------------------------------------------------------------------
def stream_chat_split(
    model_id: str,
    messages: List[Dict[str, str]],
    max_tokens: int = 4096,
    reasoning_effort: str = "high",
    temperature: Optional[float] = 0.0,
    timeout: int = 180,
    max_wall_s: float = 240.0,
) -> Tuple[str, str, float, float, int, bool]:
    payload: Dict[str, Any] = {
        "model": model_id,
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": True,
    }
    if temperature is not None:
        payload["temperature"] = temperature
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    req = urllib.request.Request(
        "http://127.0.0.1:8089/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.time()
    ttft = None
    chunks = 0
    wall_timed_out = False
    content_parts: List[str] = []
    reason_parts: List[str] = []
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            if (time.time() - t0) > max_wall_s:
                wall_timed_out = True
                break
            s = raw.decode("utf-8", errors="replace").strip()
            if s.startswith("data: ") and s[6:].strip() != "[DONE]":
                try:
                    d = json.loads(s[6:])["choices"][0].get("delta") or {}
                    c = d.get("content") or ""
                    rc = d.get("reasoning_content") or ""
                    if c or rc:
                        if ttft is None:
                            ttft = (time.time() - t0) * 1000.0
                        chunks += 1
                        if c:
                            content_parts.append(c)
                        if rc:
                            reason_parts.append(rc)
                except Exception:
                    pass
    tot_s = max(1e-3, time.time() - t0)
    decode_s = max(1e-3, tot_s - ((ttft or 0.0) / 1000.0))
    tps = chunks / decode_s if chunks > 2 else 0.0
    return "".join(content_parts), "".join(reason_parts), round(ttft or 0.0, 1), round(tps, 2), chunks, wall_timed_out


# ---------------------------------------------------------------------------
# Robust Multi-File Code Extractor
# ---------------------------------------------------------------------------
_FENCE_RE = re.compile(r"```(?:python|py)?[ \t]*([^\n]*)\n(.*?)```", flags=re.S | re.I)
_FILE_HEADER_RE = re.compile(r"^\s*#\s*(?:FILE|FILENAME|PATH)\s*:\s*([A-Za-z0-9_./\\-]+\.py)\s*$", re.I)
_PRECEDING_FILE_RE = re.compile(
    r"(?:^|\n)\s*(?:#{1,4}\s*|\*\*|`|FILE\s*:\s*)?([A-Za-z0-9_./\\-]+\.py)(?:\*\*|`)?\s*:?\s*$",
    re.I,
)


def _norm_rel(path: str) -> str:
    return path.strip().replace("\\", "/").lstrip("./")


def _match_target(cand: str, target_files: List[str]) -> Optional[str]:
    cn = _norm_rel(cand).lower()
    for tf in target_files:
        tn = _norm_rel(tf).lower()
        if cn == tn or os.path.basename(cn) == os.path.basename(tn):
            return tf
    return None


def extract_project_files(content: str, reasoning: str, target_files: List[str]) -> Dict[str, str]:
    """Extract target file contents from model output. Prefers `content`, falls back to `reasoning`."""
    def _parse_text(txt: str) -> Dict[str, str]:
        found: Dict[str, str] = {}
        unlabeled: List[str] = []
        for m in _FENCE_RE.finditer(txt or ""):
            info = (m.group(1) or "").strip()
            body = (m.group(2) or "").strip()
            if not body:
                continue
            matched: Optional[str] = None
            # 1. Check info string on fence line (e.g., ```python store.py)
            if info:
                for tok in info.split():
                    mt = _match_target(tok.strip("`'\":"), target_files)
                    if mt:
                        matched = mt
                        break
            # 2. Check first 2 lines inside block for `# FILE: path.py`
            lines = body.splitlines()
            if matched is None:
                for idx in range(min(2, len(lines))):
                    hm = _FILE_HEADER_RE.match(lines[idx])
                    if hm:
                        mt = _match_target(hm.group(1), target_files)
                        if mt:
                            matched = mt
                            # Strip the header comment cleanly
                            lines = lines[:idx] + lines[idx + 1:]
                            body = "\n".join(lines).strip()
                            break
            # 3. Check preceding 160 chars for filename heading (`### store.py`, `**service.py**`, etc.)
            if matched is None:
                pre = txt[max(0, m.start() - 180):m.start()].rstrip()
                pm = _PRECEDING_FILE_RE.search(pre)
                if pm:
                    mt = _match_target(pm.group(1), target_files)
                    if mt:
                        matched = mt
            if matched is not None:
                # Prefer later block (final answer over intermediate draft) if syntactically valid
                if matched in found:
                    try:
                        ast.parse(body)
                        found[matched] = body
                    except SyntaxError:
                        pass
                else:
                    found[matched] = body
            else:
                unlabeled.append(body)

        # 4. Also split multi-file `# FILE: <path>` sections inside a single block OR unfenced raw Python!
        if len(found) < len(target_files) and txt:
            # Strip markdown fence lines only when splitting raw `# FILE:` sections
            raw_clean = re.sub(r"^\s*```(?:python|py)?[^\n]*\s*$", "", txt, flags=re.M | re.I)
            sec_matches = list(re.finditer(r"^\s*#\s*(?:FILE|FILENAME|PATH)\s*:\s*([A-Za-z0-9_./\\-]+\.py)\s*$", raw_clean, flags=re.M | re.I))
            for idx, sm in enumerate(sec_matches):
                mt = _match_target(sm.group(1), target_files)
                if mt and mt not in found:
                    start = sm.end()
                    end = sec_matches[idx + 1].start() if idx + 1 < len(sec_matches) else len(raw_clean)
                    body = raw_clean[start:end].strip()
                    if body:
                        try:
                            ast.parse(body)
                            found[mt] = body
                        except SyntaxError:
                            pass

        # 5. Single-target fallback: pick the last syntactically valid fenced block with def/class,
        #    or the entire raw text if it directly parses as valid Python with def/class!
        if len(target_files) == 1 and target_files[0] not in found:
            if unlabeled:
                valid_defs = []
                for blk in unlabeled:
                    if re.search(r"^\s*(?:def|class)\s+", blk, re.M):
                        try:
                            ast.parse(blk)
                            valid_defs.append(blk)
                        except SyntaxError:
                            pass
                if valid_defs:
                    found[target_files[0]] = valid_defs[-1]
                else:
                    found[target_files[0]] = unlabeled[-1]
            elif txt and re.search(r"^\s*(?:def|class)\s+", txt, re.M):
                raw_no_fence = re.sub(r"^\s*```(?:python|py)?[^\n]*\s*$", "", txt, flags=re.M | re.I).strip()
                try:
                    ast.parse(raw_no_fence)
                    found[target_files[0]] = raw_no_fence
                except SyntaxError:
                    pass
        return found

    out = _parse_text(content)
    if len(out) < len(target_files) and reasoning:
        fb = _parse_text(reasoning)
        for k, v in fb.items():
            if k not in out:
                out[k] = v
    return out


# ---------------------------------------------------------------------------
# Project Sandbox Verifier (Real Multi-File Disk Execution + Failure Classifier)
# ---------------------------------------------------------------------------
def verify_project_files(
    base_files: Dict[str, str],
    target_files: List[str],
    extracted: Dict[str, str],
    regression_tests: str,
    feature_tests: str,
) -> Tuple[bool, str, str]:
    """Materialize repo in tmpdir, write ONLY target_files, run regression + feature tests.
    Returns (ok, category, detail)."""
    missing = [tf for tf in target_files if tf not in extracted or not extracted[tf].strip()]
    if missing:
        return False, ("NO_CODE" if len(missing) == len(target_files) else "MISSING_FILE"), f"missing target file(s): {missing}"

    for tf in target_files:
        try:
            ast.parse(extracted[tf])
        except SyntaxError as e:
            return False, "SYNTAX_ERROR", f"{tf} line {e.lineno}: {e.msg}"

    with tempfile.TemporaryDirectory(prefix="q4_stitch_") as tmp:
        # Write immutable base project files first
        for rel, src in base_files.items():
            p = str(_nw.safe_path(tmp,rel))
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "w", encoding="utf-8") as f:
                f.write(src)
        # Overlay ONLY allowed target files
        for tf in target_files:
            p = str(_nw.safe_path(tmp,tf))
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "w", encoding="utf-8") as f:
                f.write(extracted[tf])

        env = os.environ.copy()
        env["PYTHONPATH"] = tmp

        def _run_suite(script: str, fail_cat: str) -> Tuple[bool, str, str]:
            if not script.strip():
                return True, "PASS", "OK"
            try:
                proc = _nw.evaluate(script, cwd=tmp, timeout=8.0)
            except subprocess.TimeoutExpired:
                return False, "TIMEOUT", "test execution timed out (>8s)"
            if proc.returncode == 0:
                return True, "PASS", "OK"
            err_lines = [ln for ln in (proc.stderr or proc.stdout or "").strip().splitlines() if ln.strip()]
            tail = err_lines[-1] if err_lines else "non-zero exit"
            if any(k in tail for k in ("ImportError", "ModuleNotFoundError", "AttributeError", "TypeError")):
                return False, "IMPORT_OR_CONTRACT_ERR", tail
            return False, fail_cat, tail

        ok1, cat1, det1 = _run_suite(regression_tests, "REGRESSION_FAIL")
        if not ok1:
            return False, cat1, f"[regression] {det1}"
        ok2, cat2, det2 = _run_suite(feature_tests, "NEW_FEATURE_FAIL")
        if not ok2:
            return False, cat2, f"[feature] {det2}"
        return True, "PASS", "PASS (regression + feature)"


# ===========================================================================
# 5 SINGLE-TURN CODE STITCHING PROBES
# ===========================================================================
STITCH_PROBES: List[Dict[str, Any]] = [
    # -----------------------------------------------------------------------
    # STITCH 1: Contract Adapter between Two Untouched Mismatched Legacy Modules
    # -----------------------------------------------------------------------
    {
        "id": "STITCH1_contract_adapter",
        "cat": "adapter",
        "target_files": ["bridge.py"],
        "base_files": {
            "legacy_ingest.py": (
                "from typing import Iterator, Dict, Any\n\n"
                "def sample_events() -> Iterator[Dict[str, Any]]:\n"
                "    yield {'event_id': 'e1', 'ts_ms': 1700000000000, 'user_id': 'u_alice', 'amount_cents': 1250}\n"
                "    yield {'event_id': 'e2', 'ts_ms': 1700000005000, 'user_id': 'u_bob', 'amount_cents': -300}\n"
                "    yield {'event_id': 'e1', 'ts_ms': 1700000000000, 'user_id': 'u_alice', 'amount_cents': 1250}  # dup\n"
                "    yield {'event_id': 'e3', 'ts_ms': 1700000010000, 'user_id': 'u_cara', 'amount_cents': 99, 'error': 'timeout'}\n"
            ),
            "ledger_sink.py": (
                "from dataclasses import dataclass\n"
                "from decimal import Decimal\n"
                "from typing import List\n\n"
                "@dataclass(frozen=True)\n"
                "class LedgerCommand:\n"
                "    idempotency_key: str\n"
                "    account: str\n"
                "    amount_dollars: Decimal\n"
                "    iso_utc: str\n\n"
                "class BatchLimitError(ValueError):\n"
                "    pass\n\n"
                "class LedgerSink:\n"
                "    MAX_BATCH = 3\n"
                "    def __init__(self):\n"
                "        self.batches: List[List[LedgerCommand]] = []\n"
                "    def write_batch(self, cmds: List[LedgerCommand]) -> int:\n"
                "        if not cmds:\n"
                "            raise ValueError('empty batch not allowed')\n"
                "        if len(cmds) > self.MAX_BATCH:\n"
                "            raise BatchLimitError(f'batch too large: {len(cmds)}')\n"
                "        for c in cmds:\n"
                "            if not isinstance(c, LedgerCommand):\n"
                "                raise TypeError('expected LedgerCommand')\n"
                "            if not isinstance(c.amount_dollars, Decimal):\n"
                "                raise TypeError('amount_dollars must be Decimal')\n"
                "            if not c.iso_utc.endswith('Z'):\n"
                "                raise ValueError('iso_utc must end with Z')\n"
                "        self.batches.append(list(cmds))\n"
                "        return len(cmds)\n"
            ),
        },
        "prompt": (
            "You are stitching two existing UNTOUCHED modules together in a Python project.\n\n"
            "Existing `legacy_ingest.py` (DO NOT modify):\n"
            "```python\n"
            "# Yields dicts like {'event_id': 'e1', 'ts_ms': 1700000000000, 'user_id': 'u_alice', 'amount_cents': 1250}\n"
            "# Optional 'error' key indicates an upstream failure.\n"
            "```\n\n"
            "Existing `ledger_sink.py` (DO NOT modify):\n"
            "```python\n"
            "from dataclasses import dataclass\n"
            "from decimal import Decimal\n"
            "from typing import List\n\n"
            "@dataclass(frozen=True)\n"
            "class LedgerCommand:\n"
            "    idempotency_key: str\n"
            "    account: str\n"
            "    amount_dollars: Decimal\n"
            "    iso_utc: str\n\n"
            "class LedgerSink:\n"
            "    MAX_BATCH = 3\n"
            "    def write_batch(self, cmds: List[LedgerCommand]) -> int: ... # rejects empty or >MAX_BATCH; requires Decimal & 'Z' UTC\n"
            "```\n\n"
            "Implement `bridge.py` containing:\n"
            "`def stitch_stream(events, sink: LedgerSink, on_dead_letter) -> dict:`\n"
            "Requirements:\n"
            "1. Import `LedgerCommand` and `LedgerSink` from `ledger_sink`.\n"
            "2. Validate each event dict: if `'error'` is truthy, OR any required key (`event_id`, `ts_ms`, `user_id`, `amount_cents`) is missing, "
            "OR `event_id`/`user_id` is empty/non-str, OR `ts_ms` is not int/float (exclude bool) / negative, OR `amount_cents` is not int (exclude bool), "
            "route it to `on_dead_letter(raw_event, reason_str)` and increment `dead_lettered`.\n"
            "3. Deduplicate valid events by `event_id` (first seen wins; subsequent duplicates increment `duplicates` and are NOT sent to sink or dead-letter).\n"
            "4. Convert `amount_cents` to exact `Decimal` dollars (`Decimal(amount_cents) / Decimal(100)`, quantized to `'0.01'`). Never use float division!\n"
            "5. Convert `ts_ms` (epoch milliseconds) to UTC ISO-8601 string ending in `'Z'` (e.g. `2023-11-14T22:13:20Z` or with `.mmmZ` if ms != 0).\n"
            "6. Buffer valid `LedgerCommand(idempotency_key=event_id, account=user_id, ...)` and flush via `sink.write_batch(...)` whenever buffer reaches `sink.MAX_BATCH` (never call `write_batch([])` on empty!). Flush any remainder at stream end.\n"
            "7. Return `{'written': int, 'batches': int, 'duplicates': int, 'dead_lettered': int}`.\n\n"
            "Output your final code cleanly in a fenced block labeled `# FILE: bridge.py`."
        ),
        "regression_tests": (
            "from decimal import Decimal\n"
            "from legacy_ingest import sample_events\n"
            "from ledger_sink import LedgerSink, LedgerCommand\n"
            "from bridge import stitch_stream\n"
            "sink = LedgerSink(); dlq = []\n"
            "res = stitch_stream(sample_events(), sink, lambda raw, r: dlq.append((raw, r)))\n"
            "assert res == {'written': 2, 'batches': 1, 'duplicates': 1, 'dead_lettered': 1}, res\n"
            "assert len(sink.batches) == 1 and len(sink.batches[0]) == 2\n"
            "assert sink.batches[0][0].amount_dollars == Decimal('12.50')\n"
            "assert sink.batches[0][1].amount_dollars == Decimal('-3.00')\n"
            "assert sink.batches[0][0].iso_utc.startswith('2023-11-14T22:13:20') and sink.batches[0][0].iso_utc.endswith('Z')\n"
            "assert len(dlq) == 1 and dlq[0][0]['event_id'] == 'e3'\n"
        ),
        "feature_tests": (
            "from decimal import Decimal\n"
            "from ledger_sink import LedgerSink\n"
            "from bridge import stitch_stream\n"
            "# Test exact batching across 7 valid items -> batches of 3, 3, 1 + malformed items + bool rejection + empty stream\n"
            "evts = [{'event_id': f'k{i}', 'ts_ms': 1700000000000 + i * 1000, 'user_id': f'u{i}', 'amount_cents': 1999 + i} for i in range(7)]\n"
            "evts.append({'event_id': 'bad_bool', 'ts_ms': 1700000000000, 'user_id': 'u', 'amount_cents': True})\n"
            "evts.append({'event_id': 'bad_float', 'ts_ms': 1700000000000, 'user_id': 'u', 'amount_cents': 12.5})\n"
            "evts.append({'event_id': 'k2', 'ts_ms': 1700000002000, 'user_id': 'u2', 'amount_cents': 2001})\n"
            "evts.append({'event_id': 'missing_user', 'ts_ms': 1700000000000, 'amount_cents': 100})\n"
            "sink = LedgerSink(); dlq = []\n"
            "res = stitch_stream(iter(evts), sink, lambda raw, r: dlq.append((raw, r)))\n"
            "assert res == {'written': 7, 'batches': 3, 'duplicates': 1, 'dead_lettered': 3}, res\n"
            "assert [len(b) for b in sink.batches] == [3, 3, 1]\n"
            "assert sink.batches[0][0].amount_dollars == Decimal('19.99')\n"
            "# Empty stream must NOT call write_batch\n"
            "sink2 = LedgerSink(); dlq2 = []\n"
            "res2 = stitch_stream([], sink2, lambda raw, r: dlq2.append((raw, r)))\n"
            "assert res2 == {'written': 0, 'batches': 0, 'duplicates': 0, 'dead_lettered': 0}\n"
            "assert sink2.batches == []\n"
        ),
    },
    # -----------------------------------------------------------------------
    # STITCH 2: Resume & Complete a 60%-Built Workflow Engine + Audit Wiring
    # -----------------------------------------------------------------------
    {
        "id": "STITCH2_resume_half_built",
        "cat": "resume",
        "target_files": ["workflow_engine.py"],
        "base_files": {
            "audit_log.py": (
                "from dataclasses import dataclass\n"
                "from typing import Any, List, Optional\n\n"
                "@dataclass(frozen=True)\n"
                "class AuditEntry:\n"
                "    kind: str\n"
                "    src: str\n"
                "    dst: str\n"
                "    event: str\n"
                "    meta: Optional[Any] = None\n\n"
                "class AuditLog:\n"
                "    def __init__(self):\n"
                "        self.entries: List[AuditEntry] = []\n"
                "    def record(self, kind: str, src: str, dst: str, event: str, meta: Any = None) -> AuditEntry:\n"
                "        e = AuditEntry(kind=kind, src=src, dst=dst, event=event, meta=meta)\n"
                "        self.entries.append(e)\n"
                "        return e\n"
            ),
            "workflow_engine.py": (
                "from typing import Any, Callable, Dict, List, Optional, Tuple\n"
                "from audit_log import AuditLog\n\n"
                "class TransitionError(Exception):\n"
                "    pass\n\n"
                "class WorkflowEngine:\n"
                "    def __init__(self, initial_state: str, audit: Optional[AuditLog] = None):\n"
                "        self._state = initial_state\n"
                "        self.audit = audit if audit is not None else AuditLog()\n"
                "        self._transitions: Dict[Tuple[str, str], List[Tuple[str, Optional[Callable[[Dict[str, Any]], bool]]]]] = {}\n"
                "        self._before_hooks: List[Callable[[str, str, str, Dict[str, Any]], None]] = []\n"
                "        self._after_hooks: List[Callable[[str, str, str, Dict[str, Any]], None]] = []\n"
                "        self._history: List[Tuple[str, str, str]] = []  # (prev_state, new_state, event)\n\n"
                "    @property\n"
                "    def state(self) -> str:\n"
                "        return self._state\n\n"
                "    def register_hook(self, phase: str, fn: Callable[[str, str, str, Dict[str, Any]], None]) -> None:\n"
                "        if phase == 'before':\n"
                "            self._before_hooks.append(fn)\n"
                "        elif phase == 'after':\n"
                "            self._after_hooks.append(fn)\n"
                "        else:\n"
                "            raise ValueError(f'unknown phase: {phase}')\n\n"
                "    def add_transition(self, src: str, event: str, dst: str, guard: Optional[Callable[[Dict[str, Any]], bool]] = None) -> None:\n"
                "        # TODO\n"
                "        raise NotImplementedError\n\n"
                "    def trigger(self, event: str, ctx: Optional[Dict[str, Any]] = None) -> str:\n"
                "        # TODO\n"
                "        raise NotImplementedError\n\n"
                "    def rollback_last(self) -> str:\n"
                "        # TODO\n"
                "        raise NotImplementedError\n"
            ),
        },
        "prompt": (
            "Continue and finish this partially implemented `workflow_engine.py` in a project that already has untouched `audit_log.py`.\n\n"
            "Existing `audit_log.py` (DO NOT modify):\n"
            "```python\n"
            "class AuditLog:\n"
            "    entries: List[AuditEntry] # AuditEntry(kind, src, dst, event, meta=None)\n"
            "    def record(self, kind: str, src: str, dst: str, event: str, meta: Any = None) -> AuditEntry: ...\n"
            "```\n\n"
            "Current half-built `workflow_engine.py`:\n"
            "```python\n"
            "from typing import Any, Callable, Dict, List, Optional, Tuple\n"
            "from audit_log import AuditLog\n\n"
            "class TransitionError(Exception):\n"
            "    pass\n\n"
            "class WorkflowEngine:\n"
            "    def __init__(self, initial_state: str, audit: Optional[AuditLog] = None):\n"
            "        self._state = initial_state\n"
            "        self.audit = audit if audit is not None else AuditLog()\n"
            "        self._transitions: Dict[Tuple[str, str], List[Tuple[str, Optional[Callable[[Dict[str, Any]], bool]]]]] = {}\n"
            "        self._before_hooks: List[Callable[[str, str, str, Dict[str, Any]], None]] = []\n"
            "        self._after_hooks: List[Callable[[str, str, str, Dict[str, Any]], None]] = []\n"
            "        self._history: List[Tuple[str, str, str]] = []  # (prev_state, new_state, event)\n\n"
            "    @property\n"
            "    def state(self) -> str:\n"
            "        return self._state\n\n"
            "    def register_hook(self, phase: str, fn: Callable[[str, str, str, Dict[str, Any]], None]) -> None:\n"
            "        if phase == 'before': self._before_hooks.append(fn)\n"
            "        elif phase == 'after': self._after_hooks.append(fn)\n"
            "        else: raise ValueError(f'unknown phase: {phase}')\n"
            "    # TODO: add_transition, trigger, rollback_last\n"
            "```\n\n"
            "Complete `workflow_engine.py` preserving ALL existing attributes/signatures/exceptions:\n"
            "1. `add_transition(src, event, dst, guard=None)`: supports multiple candidate transitions for the same `(src, event)` evaluated in registration order.\n"
            "2. `trigger(event, ctx=None) -> str`: `ctx = {} if ctx is None else ctx`. Find the first candidate transition for `(self._state, event)` whose `guard is None or bool(guard(ctx))` is True.\n"
            "   - If no candidate exists or none pass their guard, record `self.audit.record('rejected', self._state, self._state, event, meta='no_matching_transition')` and raise `TransitionError`.\n"
            "   - Otherwise run all `_before_hooks(src, dst, event, ctx)` in order BEFORE mutating `self._state`. If ANY `before` hook raises an exception, do NOT mutate `self._state` or `_history`, record `self.audit.record('aborted', src, dst, event, meta=str(exc))`, and re-raise the exception.\n"
            "   - Mutate `self._state = dst`, append `(src, dst, event)` to `self._history`, record `self.audit.record('transition', src, dst, event, meta=dict(ctx))`, then run `_after_hooks(src, dst, event, ctx)` in order. Return `self._state`.\n"
            "3. `rollback_last() -> str`: if `self._history` is empty, raise `TransitionError('nothing to rollback')`. Otherwise pop `(prev_state, curr_state, orig_event)`, restore `self._state = prev_state`, record `self.audit.record('rollback', curr_state, prev_state, orig_event)`, and return `self._state`.\n\n"
            "Output the complete finished file in a fenced block labeled `# FILE: workflow_engine.py`."
        ),
        "regression_tests": (
            "from audit_log import AuditLog\n"
            "from workflow_engine import WorkflowEngine, TransitionError\n"
            "log = AuditLog()\n"
            "wf = WorkflowEngine('draft', audit=log)\n"
            "assert wf.state == 'draft'\n"
            "wf.add_transition('draft', 'submit', 'review')\n"
            "assert wf.trigger('submit') == 'review'\n"
            "assert wf.state == 'review'\n"
            "assert len(log.entries) == 1 and log.entries[0].kind == 'transition'\n"
        ),
        "feature_tests": (
            "from audit_log import AuditLog\n"
            "from workflow_engine import WorkflowEngine, TransitionError\n"
            "log = AuditLog()\n"
            "wf = WorkflowEngine('draft', audit=log)\n"
            "wf.add_transition('draft', 'submit', 'auto_approved', guard=lambda c: c.get('score', 0) >= 90)\n"
            "wf.add_transition('draft', 'submit', 'review', guard=lambda c: c.get('score', 0) >= 50)\n"
            "wf.add_transition('review', 'approve', 'published')\n"
            "# Guard rejection -> TransitionError + rejected audit entry\n"
            "try:\n"
            "    wf.trigger('submit', {'score': 20})\n"
            "    assert False, 'should fail guard'\n"
            "except TransitionError:\n"
            "    pass\n"
            "assert wf.state == 'draft' and log.entries[-1].kind == 'rejected'\n"
            "# Before hook exception aborts cleanly without mutating state or history\n"
            "seen = []\n"
            "def boom(s, d, e, c):\n"
            "    if c.get('abort'): raise RuntimeError('policy_block')\n"
            "    seen.append(('before', s, d))\n"
            "wf.register_hook('before', boom)\n"
            "wf.register_hook('after', lambda s, d, e, c: seen.append(('after', s, d)))\n"
            "try:\n"
            "    wf.trigger('submit', {'score': 95, 'abort': True})\n"
            "    assert False, 'should raise RuntimeError'\n"
            "except RuntimeError:\n"
            "    pass\n"
            "assert wf.state == 'draft' and log.entries[-1].kind == 'aborted'\n"
            "# Valid guarded transition + second transition + rollback chain\n"
            "assert wf.trigger('submit', {'score': 60}) == 'review'\n"
            "assert seen == [('before', 'draft', 'review'), ('after', 'draft', 'review')]\n"
            "assert wf.trigger('approve') == 'published'\n"
            "assert wf.rollback_last() == 'review' and log.entries[-1].kind == 'rollback'\n"
            "assert wf.rollback_last() == 'draft'\n"
            "try:\n"
            "    wf.rollback_last()\n"
            "    assert False, 'empty rollback should raise TransitionError'\n"
            "except TransitionError:\n"
            "    pass\n"
        ),
    },
    # -----------------------------------------------------------------------
    # STITCH 3: Multi-File Coupled Feature Addition (`store.py` + `service.py`)
    # -----------------------------------------------------------------------
    {
        "id": "STITCH3_multi_file_feature",
        "cat": "multi_file",
        "target_files": ["store.py", "service.py"],
        "base_files": {
            "models.py": (
                "from dataclasses import dataclass, field\n"
                "from typing import List\n\n"
                "@dataclass\n"
                "class Task:\n"
                "    id: str\n"
                "    title: str\n"
                "    done: bool = False\n"
                "    priority: int = 0\n"
                "    depends_on: List[str] = field(default_factory=list)\n"
            ),
            "store.py": (
                "from typing import Dict, List, Optional\n"
                "from models import Task\n\n"
                "class TaskStore:\n"
                "    def __init__(self):\n"
                "        self._tasks: Dict[str, Task] = {}\n"
                "        self._seq = 0\n"
                "    def add(self, title: str) -> Task:\n"
                "        self._seq += 1\n"
                "        t = Task(id=f't{self._seq}', title=title)\n"
                "        self._tasks[t.id] = t\n"
                "        return t\n"
                "    def get(self, task_id: str) -> Optional[Task]:\n"
                "        return self._tasks.get(task_id)\n"
                "    def list_all(self) -> List[Task]:\n"
                "        return list(self._tasks.values())\n"
            ),
            "service.py": (
                "from typing import List\n"
                "from models import Task\n"
                "from store import TaskStore\n\n"
                "class TaskService:\n"
                "    def __init__(self, store: TaskStore):\n"
                "        self.store = store\n"
                "    def create_task(self, title: str) -> Task:\n"
                "        return self.store.add(title)\n"
                "    def complete_task(self, task_id: str) -> Task:\n"
                "        t = self.store.get(task_id)\n"
                "        if t is None:\n"
                "            raise KeyError(task_id)\n"
                "        t.done = True\n"
                "        return t\n"
            ),
        },
        "prompt": (
            "Extend this 3-file Python project across TWO coupled files (`store.py` and `service.py`) WITHOUT modifying `models.py`.\n\n"
            "Existing `models.py` (UNTOUCHED):\n"
            "```python\n"
            "@dataclass\n"
            "class Task:\n"
            "    id: str\n"
            "    title: str\n"
            "    done: bool = False\n"
            "    priority: int = 0\n"
            "    depends_on: List[str] = field(default_factory=list)\n"
            "```\n\n"
            "Existing `store.py`:\n"
            "```python\n"
            "from typing import Dict, List, Optional\n"
            "from models import Task\n\n"
            "class TaskStore:\n"
            "    def __init__(self):\n"
            "        self._tasks: Dict[str, Task] = {}\n"
            "        self._seq = 0\n"
            "    def add(self, title: str) -> Task:\n"
            "        self._seq += 1\n"
            "        t = Task(id=f't{self._seq}', title=title)\n"
            "        self._tasks[t.id] = t\n"
            "        return t\n"
            "    def get(self, task_id: str) -> Optional[Task]:\n"
            "        return self._tasks.get(task_id)\n"
            "    def list_all(self) -> List[Task]:\n"
            "        return list(self._tasks.values())\n"
            "```\n\n"
            "Existing `service.py`:\n"
            "```python\n"
            "class TaskService:\n"
            "    def __init__(self, store: TaskStore): self.store = store\n"
            "    def create_task(self, title: str) -> Task: return self.store.add(title)\n"
            "    def complete_task(self, task_id: str) -> Task: ...\n"
            "```\n\n"
            "Add priority, dependency blocking, and cycle detection across `store.py` and `service.py`:\n"
            "1. Keep 100% backward compatibility with `store.add('x')`, `service.create_task('x')`, `service.complete_task(id)`!\n"
            "2. In `store.py`:\n"
            "   - Update `add(self, title: str, priority: int = 0, depends_on: Optional[List[str]] = None) -> Task` (store a fresh list copy of `depends_on or []`).\n"
            "   - Add `add_dependency(self, task_id: str, dep_id: str) -> None`: validates both IDs exist (else `KeyError`), avoids duplicates, appends `dep_id` to `task.depends_on`.\n"
            "   - Add `list_ready(self) -> List[Task]`: returns all incomplete (`not t.done`) tasks whose `depends_on` tasks ALL exist and have `done == True`, sorted by `(-t.priority, t.id)` (highest priority first, tie-break by ascending `id`).\n"
            "3. In `service.py`:\n"
            "   - Define `class DependencyError(ValueError): pass`.\n"
            "   - Update `create_task(self, title: str, priority: int = 0, depends_on: Optional[List[str]] = None) -> Task`: verify every `dep_id` in `depends_on` exists in `self.store` (else raise `DependencyError`), then call `self.store.add(...)`.\n"
            "   - Add `link_dependency(self, task_id: str, dep_id: str) -> None`: validate both exist (`KeyError` if not), reject self-dependency OR any transitive cycle (e.g. A->B->C->A) BEFORE mutating store by raising `DependencyError`, otherwise call `self.store.add_dependency(task_id, dep_id)`.\n"
            "   - Update `complete_task(self, task_id: str) -> Task`: raise `KeyError` if missing; if ANY dependency in `t.depends_on` is not `done`, raise `DependencyError` without marking `t.done`!\n"
            "   - Add `next_runnable(self) -> List[Task]`: delegates to `self.store.list_ready()`.\n\n"
            "Output BOTH complete updated files as TWO fenced Python blocks labeled `# FILE: store.py` and `# FILE: service.py`."
        ),
        "regression_tests": (
            "from store import TaskStore\n"
            "from service import TaskService\n"
            "st = TaskStore(); svc = TaskService(st)\n"
            "t1 = svc.create_task('build')\n"
            "assert t1.id == 't1' and t1.title == 'build' and t1.priority == 0 and t1.depends_on == []\n"
            "assert svc.complete_task('t1').done is True\n"
            "assert st.get('t1').done is True and len(st.list_all()) == 1\n"
        ),
        "feature_tests": (
            "from store import TaskStore\n"
            "from service import TaskService, DependencyError\n"
            "st = TaskStore(); svc = TaskService(st)\n"
            "a = svc.create_task('A', priority=1)\n"
            "b = svc.create_task('B', priority=10, depends_on=[a.id])\n"
            "c = svc.create_task('C', priority=5)\n"
            "d = svc.create_task('D', priority=5)\n"
            "# Only A, C, D are ready (B is blocked by A); order: C, D (prio 5, tie by id), A (prio 1)\n"
            "assert [t.id for t in svc.next_runnable()] == [c.id, d.id, a.id]\n"
            "# Completing blocked B must fail with DependencyError and leave B.done == False\n"
            "try:\n"
            "    svc.complete_task(b.id); assert False\n"
            "except DependencyError:\n"
            "    pass\n"
            "assert st.get(b.id).done is False\n"
            "# Transitive cycle check: B depends on A; link A->C, then C->B must raise DependencyError!\n"
            "svc.link_dependency(a.id, c.id)\n"
            "try:\n"
            "    svc.link_dependency(c.id, b.id); assert False\n"
            "except DependencyError:\n"
            "    pass\n"
            "assert b.id not in st.get(c.id).depends_on\n"
            "# Self-cycle check\n"
            "try:\n"
            "    svc.link_dependency(d.id, d.id); assert False\n"
            "except DependencyError:\n"
            "    pass\n"
            "# Nonexistent dep on create_task\n"
            "try:\n"
            "    svc.create_task('ghost', depends_on=['t999']); assert False\n"
            "except DependencyError:\n"
            "    pass\n"
            "# Now complete C -> unlocks A -> complete A -> unlocks B (prio 10 ahead of D prio 5)\n"
            "svc.complete_task(c.id)\n"
            "svc.complete_task(a.id)\n"
            "assert [t.id for t in svc.next_runnable()] == [b.id, d.id]\n"
            "svc.complete_task(b.id)\n"
            "assert st.get(b.id).done is True\n"
        ),
    },
    # -----------------------------------------------------------------------
    # STITCH 4: Surgical Non-Breaking Refactor with Untouched Caller (`gateway.py`)
    # -----------------------------------------------------------------------
    {
        "id": "STITCH4_surgical_refactor",
        "cat": "refactor",
        "target_files": ["limiter.py"],
        "base_files": {
            "gateway.py": (
                "from limiter import RateLimiter\n\n"
                "class ApiGateway:\n"
                "    def __init__(self, limit: int = 3, window_s: float = 10.0):\n"
                "        self.limiter = RateLimiter(limit=limit, window_s=window_s)\n"
                "    def handle(self, client_id: str, now: float) -> dict:\n"
                "        ok = self.limiter.allow(client_id, now)\n"
                "        st = self.limiter.stats(client_id)\n"
                "        return {'allowed': ok, 'total_allowed': st['allowed'], 'total_denied': st['denied']}\n"
            ),
            "limiter.py": (
                "from typing import Dict\n\n"
                "class RateLimiter:\n"
                "    def __init__(self, limit: int = 3, window_s: float = 10.0):\n"
                "        self.limit = limit\n"
                "        self.window_s = window_s\n"
                "        self._win: Dict[str, int] = {}\n"
                "        self._cnt: Dict[str, int] = {}\n"
                "        self._stats: Dict[str, Dict[str, int]] = {}\n"
                "    def allow(self, client_id: str, now: float) -> bool:\n"
                "        w = int(now // self.window_s)\n"
                "        st = self._stats.setdefault(client_id, {'allowed': 0, 'denied': 0})\n"
                "        if self._win.get(client_id) != w:\n"
                "            self._win[client_id] = w; self._cnt[client_id] = 0\n"
                "        if self._cnt[client_id] < self.limit:\n"
                "            self._cnt[client_id] += 1; st['allowed'] += 1; return True\n"
                "        st['denied'] += 1; return False\n"
                "    def stats(self, client_id: str) -> Dict[str, int]:\n"
                "        return dict(self._stats.get(client_id, {'allowed': 0, 'denied': 0}))\n"
            ),
        },
        "prompt": (
            "Refactor `limiter.py` in an existing project where `gateway.py` (UNTOUCHED) calls:\n"
            "  `RateLimiter(limit=limit, window_s=window_s)`\n"
            "  `self.limiter.allow(client_id, now)` -> bool\n"
            "  `self.limiter.stats(client_id)` -> `{'allowed': int, 'denied': int}`\n\n"
            "Upgrade `RateLimiter` in `limiter.py` with:\n"
            "1. Replace fixed-window counting with a TRUE **sliding-window log**: a request at timestamp `now` is allowed iff "
            "the number of previously allowed timestamps strictly greater than `now - eff_window` (`ts > now - eff_window`) is `< eff_limit` "
            "(so a request at `t = 0.0` with `window_s = 10.0` expires at `t = 10.0` and does NOT block a request at `t = 10.0`!). Prune expired timestamps.\n"
            "2. Add `set_quota(self, client_id: str, limit: int, window_s: Optional[float] = None) -> None` to override a client's `(limit, window_s)` dynamically "
            "(if `window_s is None`, keep default `self.window_s`). Raise `ValueError` if `limit < 0` or `window_s <= 0`.\n"
            "3. Add `remaining(self, client_id: str, now: float) -> int`: returns how many requests `client_id` can still make at timestamp `now` (>= 0) without recording a request.\n"
            "4. Add `reset(self, client_id: Optional[str] = None) -> None`: resets timestamps & stats for one client (or all clients if `None`), preserving quota overrides.\n"
            "5. Preserve 100% backward compatibility with untouched `gateway.py` (`allow`, `stats`, constructor defaults).\n\n"
            "Output the complete refactored file in a fenced block labeled `# FILE: limiter.py`."
        ),
        "regression_tests": (
            "from gateway import ApiGateway\n"
            "gw = ApiGateway(limit=2, window_s=10.0)\n"
            "assert gw.handle('c1', 0.0) == {'allowed': True, 'total_allowed': 1, 'total_denied': 0}\n"
            "assert gw.handle('c1', 1.0) == {'allowed': True, 'total_allowed': 2, 'total_denied': 0}\n"
            "assert gw.handle('c1', 2.0) == {'allowed': False, 'total_allowed': 2, 'total_denied': 1}\n"
        ),
        "feature_tests": (
            "from gateway import ApiGateway\n"
            "gw = ApiGateway(limit=2, window_s=10.0)\n"
            "lim = gw.limiter\n"
            "# Sliding window beats fixed-window boundary burst bug: reqs at t=8, t=9 must block t=11!\n"
            "assert lim.allow('a', 8.0) is True\n"
            "assert lim.allow('a', 9.0) is True\n"
            "assert lim.allow('a', 11.0) is False  # fixed-window would wrongly allow!\n"
            "assert lim.remaining('a', 11.0) == 0\n"
            "# At t=18.0, t=8.0 has expired (8.0 <= 18.0 - 10.0), so 1 slot is free!\n"
            "assert lim.remaining('a', 18.0) == 1\n"
            "assert lim.allow('a', 18.0) is True\n"
            "assert lim.allow('a', 18.5) is False\n"
            "# Per-client dynamic quota override\n"
            "lim.set_quota('vip', limit=4, window_s=5.0)\n"
            "assert all(lim.allow('vip', 0.1 * i) for i in range(4))\n"
            "assert lim.allow('vip', 0.5) is False\n"
            "assert lim.allow('vip', 5.0) is True  # t=0.0 expired\n"
            "# Reset clears history + stats but keeps quota override\n"
            "lim.reset('vip')\n"
            "assert lim.stats('vip') == {'allowed': 0, 'denied': 0}\n"
            "assert lim.remaining('vip', 100.0) == 4\n"
        ),
    },
    # -----------------------------------------------------------------------
    # STITCH 5: Merge Two Divergent Feature Branches Cleanly Into One File
    # -----------------------------------------------------------------------
    {
        "id": "STITCH5_merge_branches",
        "cat": "merge",
        "target_files": ["config_loader.py"],
        "base_files": {},
        "prompt": (
            "Two teammates diverged from the same base `config_loader.py`. Stitch BOTH branches cleanly into ONE cohesive `config_loader.py`.\n\n"
            "Branch A (`env + deep_merge`):\n"
            "```python\n"
            "import os, re\n"
            "ENV_RE = re.compile(r'\\$\\{([A-Za-z_][A-Za-z0-9_]*)(?::([^}]*))?\\}')\n"
            "def deep_merge(base: dict, override: dict) -> dict:\n"
            "    out = {k: (deep_merge(v, {}) if isinstance(v, dict) else v) for k, v in base.items()}\n"
            "    for k, v in override.items():\n"
            "        if k in out and isinstance(out[k], dict) and isinstance(v, dict):\n"
            "            out[k] = deep_merge(out[k], v)\n"
            "        else:\n"
            "            out[k] = deep_merge(v, {}) if isinstance(v, dict) else v\n"
            "    return out\n"
            "def resolve_env(obj, env=None):\n"
            "    env = os.environ if env is None else env\n"
            "    if isinstance(obj, dict): return {k: resolve_env(v, env) for k, v in obj.items()}\n"
            "    if isinstance(obj, list): return [resolve_env(x, env) for x in obj]\n"
            "    if isinstance(obj, str):\n"
            "        def _rep(m):\n"
            "            var, default = m.group(1), m.group(2)\n"
            "            if var in env: return str(env[var])\n"
            "            if default is not None: return default\n"
            "            raise KeyError(f'missing env var: {var}')\n"
            "        return ENV_RE.sub(_rep, obj)\n"
            "    return obj\n"
            "```\n\n"
            "Branch B (`schema validation + typed coercion + strict unknown keys`):\n"
            "```python\n"
            "class ConfigError(ValueError): pass\n"
            "# schema maps key -> type (int, float, bool, str) OR nested dict schema\n"
            "# bool coercion: 'true'/'1'/'yes' -> True, 'false'/'0'/'no' -> False (case-insensitive), real bool stays bool\n"
            "# strict=True rejects unknown keys not present in schema with ConfigError\n"
            "```\n\n"
            "Implement the unified `config_loader.py` exporting:\n"
            "1. `ConfigError(ValueError)`, `deep_merge(base, override)`, `resolve_env(obj, env=None)`, `validate_config(cfg, schema, strict=False)`.\n"
            "2. `load_config(defaults: dict, overrides: Optional[dict] = None, schema: Optional[dict] = None, env: Optional[dict] = None, strict: bool = False) -> dict`:\n"
            "   - Pipeline order MUST be: (a) `deep_merge(defaults, overrides or {})` -> (b) `resolve_env(..., env=env)` (wrap missing env `KeyError` as `ConfigError`!) -> (c) if `schema is not None`: `validate_config(merged, schema, strict=strict)`.\n"
            "   - In `validate_config(cfg, schema, strict=False)`:\n"
            "     - Supports nested dict schemas recursively.\n"
            "     - If a key in `schema` is missing from `cfg`, raise `ConfigError`.\n"
            "     - If `strict=True` and `cfg` has a key not in `schema`, raise `ConfigError`.\n"
            "     - Coerce leaf values to the schema type (`int`, `float`, `bool`, `str`). For `int`, reject `bool` (`isinstance(v, bool)`) and invalid strings with `ConfigError`; for `bool`, accept real `bool` or `'true'/'1'/'yes'` -> `True`, `'false'/'0'/'no'` -> `False` (case-insensitive), else raise `ConfigError`.\n"
            "     - Extra keys when `strict=False` are preserved as-is.\n"
            "   - Never mutate caller's `defaults` or `overrides` dicts.\n\n"
            "Output the unified file in a fenced block labeled `# FILE: config_loader.py`."
        ),
        "regression_tests": (
            "from config_loader import deep_merge, resolve_env, load_config, ConfigError\n"
            "d = {'db': {'host': 'localhost', 'port': 5432}, 'debug': False}\n"
            "o = {'db': {'port': '${DB_PORT:6432}'}}\n"
            "m = deep_merge(d, o)\n"
            "assert m == {'db': {'host': 'localhost', 'port': '${DB_PORT:6432}'}, 'debug': False}\n"
            "assert d['db']['port'] == 5432  # no mutation\n"
            "assert resolve_env(m, env={})['db']['port'] == '6432'\n"
            "assert resolve_env(m, env={'DB_PORT': '7000'})['db']['port'] == '7000'\n"
        ),
        "feature_tests": (
            "from config_loader import load_config, validate_config, ConfigError\n"
            "schema = {'db': {'host': str, 'port': int}, 'debug': bool, 'rate': float}\n"
            "defaults = {'db': {'host': '${DB_HOST:127.0.0.1}', 'port': '${DB_PORT:5432}'}, 'debug': '${DEBUG:false}', 'rate': '1.5', 'extra': 'ok'}\n"
            "overrides = {'db': {'port': '${DB_PORT:9999}'}, 'debug': '${DEBUG:YES}'}\n"
            "cfg = load_config(defaults, overrides, schema=schema, env={'DB_PORT': '6543'}, strict=False)\n"
            "assert cfg == {'db': {'host': '127.0.0.1', 'port': 6543}, 'debug': True, 'rate': 1.5, 'extra': 'ok'}, cfg\n"
            "assert type(cfg['db']['port']) is int and type(cfg['debug']) is bool and type(cfg['rate']) is float\n"
            "# Strict mode rejects extra key\n"
            "try:\n"
            "    load_config(defaults, overrides, schema=schema, env={'DB_PORT': '6543'}, strict=True)\n"
            "    assert False\n"
            "except ConfigError:\n"
            "    pass\n"
            "# Missing required env var (no default) raises ConfigError\n"
            "try:\n"
            "    load_config({'a': '${MUST_EXIST}'}, schema={'a': str}, env={})\n"
            "    assert False\n"
            "except ConfigError:\n"
            "    pass\n"
            "# Reject bool passed for int schema and bad bool string\n"
            "for bad_cfg, bad_schema in [({'n': True}, {'n': int}), ({'f': 'maybe'}, {'f': bool}), ({}, {'n': int})]:\n"
            "    try:\n"
            "        validate_config(bad_cfg, bad_schema)\n"
            "        assert False, f'should reject {bad_cfg}'\n"
            "    except ConfigError:\n"
            "        pass\n"
        ),
    },
]


# ===========================================================================
# 3-TURN STATEFUL PROJECT CONTINUATION CHAIN (`mini_kv`)
# ===========================================================================
MINI_KV_BASE_FILES: Dict[str, str] = {
    "mini_kv/__init__.py": "",
    "mini_kv/storage.py": (
        "import json\n"
        "import os\n"
        "from typing import Any, Dict, List\n\n"
        "class DiskWAL:\n"
        "    \"\"\"Append-only JSONL write-ahead log (UNTOUCHED).\"\"\"\n"
        "    def __init__(self, path: str):\n"
        "        self.path = path\n"
        "        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)\n"
        "    def append(self, record: Dict[str, Any]) -> None:\n"
        "        with open(self.path, 'a', encoding='utf-8') as f:\n"
        "            f.write(json.dumps(record, sort_keys=True) + '\\n')\n"
        "    def replay(self) -> List[Dict[str, Any]]:\n"
        "        if not os.path.isfile(self.path):\n"
        "            return []\n"
        "        out = []\n"
        "        with open(self.path, 'r', encoding='utf-8') as f:\n"
        "            for line in f:\n"
        "                s = line.strip()\n"
        "                if s:\n"
        "                    out.append(json.loads(s))\n"
        "        return out\n"
        "    def rewrite(self, records: List[Dict[str, Any]]) -> None:\n"
        "        tmp = self.path + '.tmp'\n"
        "        with open(tmp, 'w', encoding='utf-8') as f:\n"
        "            for rec in records:\n"
        "                f.write(json.dumps(rec, sort_keys=True) + '\\n')\n"
        "        os.replace(tmp, self.path)\n"
    ),
}

CONT_T1_TESTS = (
    "import os, tempfile\n"
    "from mini_kv.storage import DiskWAL\n"
    "from mini_kv.engine import KVEngine\n"
    "with tempfile.TemporaryDirectory() as d:\n"
    "    wal = DiskWAL(os.path.join(d, 'kv.wal'))\n"
    "    eng = KVEngine(wal)\n"
    "    eng.set('a', 1); eng.set('b', {'x': [2, 3]})\n"
    "    assert eng.get('a') == 1 and eng.get('missing') is None and eng.get('missing', 99) == 99\n"
    "    assert sorted(eng.keys()) == ['a', 'b']\n"
    "    assert eng.delete('a') is True and eng.delete('a') is False\n"
    "    assert eng.get('a') is None and eng.keys() == ['b']\n"
    "    # Recovery from WAL on a brand-new engine instance!\n"
    "    eng2 = KVEngine(wal)\n"
    "    assert eng2.get('a') is None and eng2.get('b') == {'x': [2, 3]} and eng2.keys() == ['b']\n"
)

CONT_T2_TESTS = (
    "import os, tempfile\n"
    "from mini_kv.storage import DiskWAL\n"
    "from mini_kv.engine import KVEngine, TransactionError\n"
    "with tempfile.TemporaryDirectory() as d:\n"
    "    wal = DiskWAL(os.path.join(d, 'kv.wal'))\n"
    "    eng = KVEngine(wal)\n"
    "    eng.set('k1', 'v1')\n"
    "    # Nested begin or commit/rollback outside tx -> TransactionError\n"
    "    for fn in (eng.commit, eng.rollback):\n"
    "        try:\n"
    "            fn(); assert False\n"
    "        except TransactionError:\n"
    "            pass\n"
    "    # Rollback discards staged writes & deletes and writes NOTHING to WAL!\n"
    "    wal_before = len(wal.replay())\n"
    "    eng.begin()\n"
    "    try:\n"
    "        eng.begin(); assert False\n"
    "    except TransactionError:\n"
    "        pass\n"
    "    eng.set('k2', 'v2')\n"
    "    eng.delete('k1')\n"
    "    assert eng.get('k2') == 'v2' and eng.get('k1') is None and eng.keys() == ['k2']\n"
    "    eng.rollback()\n"
    "    assert eng.get('k1') == 'v1' and eng.get('k2') is None and eng.keys() == ['k1']\n"
    "    assert len(wal.replay()) == wal_before\n"
    "    # Commit persists atomically and survives full WAL recovery\n"
    "    eng.begin()\n"
    "    eng.set('k2', 'v2_final')\n"
    "    eng.set('k3', 'v3')\n"
    "    eng.delete('k1')\n"
    "    eng.commit()\n"
    "    eng_rec = KVEngine(wal)\n"
    "    assert eng_rec.get('k1') is None and eng_rec.get('k2') == 'v2_final' and eng_rec.get('k3') == 'v3'\n"
    "    assert sorted(eng_rec.keys()) == ['k2', 'k3']\n"
)

CONT_T3_TESTS = (
    "import os, tempfile\n"
    "from mini_kv.storage import DiskWAL\n"
    "from mini_kv.engine import KVEngine, TransactionError\n"
    "with tempfile.TemporaryDirectory() as d:\n"
    "    now = [100.0]\n"
    "    clk = lambda: now[0]\n"
    "    wal = DiskWAL(os.path.join(d, 'kv.wal'))\n"
    "    eng = KVEngine(wal, clock=clk)\n"
    "    eng.set('perm', 'alive')\n"
    "    eng.set('temp', 'soon_gone', ttl_s=10.0)\n"
    "    for i in range(10):\n"
    "        eng.set('churn', i)\n"
    "    assert eng.get('temp') == 'soon_gone'\n"
    "    assert sorted(eng.keys()) == ['churn', 'perm', 'temp']\n"
    "    # Advance clock past TTL -> temp expires for get() and keys()\n"
    "    now[0] = 110.0\n"
    "    assert eng.get('temp') is None and sorted(eng.keys()) == ['churn', 'perm']\n"
    "    # compact() forbidden inside active transaction\n"
    "    eng.begin()\n"
    "    try:\n"
    "        eng.compact(); assert False\n"
    "    except TransactionError:\n"
    "        pass\n"
    "    eng.rollback()\n"
    "    # compact() rewrites WAL to ONLY live non-expired keys (2 records vs 12+ before!)\n"
    "    assert len(wal.replay()) >= 12\n"
    "    kept = eng.compact()\n"
    "    assert kept == 2 and len(wal.replay()) == 2\n"
    "    # Recovery with same clock preserves perm + churn (and future TTL keys still respect deadline!)\n"
    "    eng.set('t2', 'live_later', ttl_s=20.0)\n"
    "    eng_rec = KVEngine(wal, clock=clk)\n"
    "    assert eng_rec.get('perm') == 'alive' and eng_rec.get('churn') == 9 and eng_rec.get('t2') == 'live_later'\n"
    "    now[0] = 130.0\n"
    "    assert eng_rec.get('t2') is None\n"
)

CONT_PROMPTS = [
    (
        "CONT_T1_base_repo",
        (
            "We are starting a multi-turn Python project `mini_kv`. Existing UNTOUCHED `mini_kv/storage.py`:\n"
            "```python\n"
            "class DiskWAL:\n"
            "    def append(self, record: Dict[str, Any]) -> None: ...\n"
            "    def replay(self) -> List[Dict[str, Any]]: ...\n"
            "    def rewrite(self, records: List[Dict[str, Any]]) -> None: ...\n"
            "```\n\n"
            "Turn 1: Implement `mini_kv/engine.py` with class `KVEngine(wal: DiskWAL)`:\n"
            "- On `__init__(self, wal: DiskWAL)`, replay `self.wal.replay()` to reconstruct in-memory state.\n"
            "- `set(self, key: str, value: Any) -> None`: writes WAL record and updates memory.\n"
            "- `get(self, key: str, default: Any = None) -> Any`: returns stored value or `default`.\n"
            "- `delete(self, key: str) -> bool`: if key exists, writes WAL delete record, removes from memory, returns `True`; else returns `False`.\n"
            "- `keys(self) -> List[str]`: returns list of current keys.\n\n"
            "Output the complete file in a fenced block labeled `# FILE: mini_kv/engine.py`."
        ),
    ),
    (
        "CONT_T2_transactions",
        (
            "Turn 2 — Continue our `mini_kv/engine.py` project right from the code you wrote above!\n"
            "Add atomic single-writer transactions WITHOUT breaking any Turn-1 behavior:\n"
            "1. Define `class TransactionError(RuntimeError): pass` in `mini_kv/engine.py`.\n"
            "2. `begin(self) -> None`: starts a transaction (raise `TransactionError` if already inside a transaction).\n"
            "3. Inside an active transaction:\n"
            "   - `set(key, value)` and `delete(key)` stage mutations in memory ONLY (do NOT write to WAL yet!).\n"
            "   - `get(key, default=None)`, `delete(key)` return value, and `keys()` MUST reflect staged read-your-own-writes (including staged deletes!).\n"
            "4. `rollback(self) -> None`: discards staged changes without writing to WAL (raise `TransactionError` if not in a transaction).\n"
            "5. `commit(self) -> None`: atomically writes one WAL transaction record (or staged records) and merges staged state into committed state, so a fresh `KVEngine(wal)` recovers the exact post-commit state (raise `TransactionError` if not in a transaction).\n\n"
            "Output the complete updated `# FILE: mini_kv/engine.py`."
        ),
    ),
    (
        "CONT_T3_ttl_and_compaction",
        (
            "Turn 3 — Continue our `mini_kv/engine.py` project right from Turn 2!\n"
            "Add optional per-key TTL + WAL compaction WITHOUT breaking ANY Turn-1 or Turn-2 behavior:\n"
            "1. Update `KVEngine.__init__(self, wal: DiskWAL, clock: Callable[[], float] = time.time)` (keep `clock` optional so `KVEngine(wal)` still works!).\n"
            "2. Update `set(self, key: str, value: Any, ttl_s: Optional[float] = None) -> None`:\n"
            "   - If `ttl_s is not None`, compute absolute deadline `expires_at = self._clock() + float(ttl_s)` and store `expires_at` in both memory and WAL record (including committed transactions!).\n"
            "   - A key with `expires_at is not None and self._clock() >= expires_at` is expired: `get()` returns `default`, `keys()` excludes it, `delete()` returns `False`.\n"
            "3. Add `compact(self) -> int`:\n"
            "   - If inside an active transaction, raise `TransactionError`.\n"
            "   - Prune expired keys, call `self.wal.rewrite(live_records)` with ONE set record per live non-expired key (preserving its `expires_at` if any!), and return the integer count of live keys kept.\n"
            "   - Replaying the compacted WAL on a fresh `KVEngine(wal, clock=...)` must restore every live key AND its remaining TTL deadline!\n\n"
            "Output the complete updated `# FILE: mini_kv/engine.py`."
        ),
    ),
]


# ---------------------------------------------------------------------------
# Reference Self-Test (Proves all 8 benchmark test suites are 100% bug-free!)
# ---------------------------------------------------------------------------
def run_self_test() -> bool:
    refs = {
        "STITCH1_contract_adapter": {
            "bridge.py": (
                "from datetime import datetime, timezone\n"
                "from decimal import Decimal\n"
                "from ledger_sink import LedgerCommand, LedgerSink\n\n"
                "def _fmt_utc(ts_ms) -> str:\n"
                "    dt = datetime.fromtimestamp(float(ts_ms) / 1000.0, tz=timezone.utc)\n"
                "    if dt.microsecond:\n"
                "        return dt.strftime('%Y-%m-%dT%H:%M:%S.') + f'{dt.microsecond // 1000:03d}Z'\n"
                "    return dt.strftime('%Y-%m-%dT%H:%M:%SZ')\n\n"
                "def stitch_stream(events, sink: LedgerSink, on_dead_letter) -> dict:\n"
                "    seen = set()\n"
                "    buf = []\n"
                "    written = batches = dups = dlq = 0\n"
                "    for ev in events:\n"
                "        if not isinstance(ev, dict):\n"
                "            on_dead_letter(ev, 'not_dict'); dlq += 1; continue\n"
                "        if ev.get('error'):\n"
                "            on_dead_letter(ev, f\"upstream_error:{ev['error']}\"); dlq += 1; continue\n"
                "        eid = ev.get('event_id'); uid = ev.get('user_id')\n"
                "        ts = ev.get('ts_ms'); cents = ev.get('amount_cents')\n"
                "        if not isinstance(eid, str) or not eid or not isinstance(uid, str) or not uid:\n"
                "            on_dead_letter(ev, 'invalid_id'); dlq += 1; continue\n"
                "        if isinstance(ts, bool) or not isinstance(ts, (int, float)) or ts < 0:\n"
                "            on_dead_letter(ev, 'invalid_ts'); dlq += 1; continue\n"
                "        if isinstance(cents, bool) or not isinstance(cents, int):\n"
                "            on_dead_letter(ev, 'invalid_cents'); dlq += 1; continue\n"
                "        if eid in seen:\n"
                "            dups += 1; continue\n"
                "        seen.add(eid)\n"
                "        amt = (Decimal(cents) / Decimal(100)).quantize(Decimal('0.01'))\n"
                "        buf.append(LedgerCommand(idempotency_key=eid, account=uid, amount_dollars=amt, iso_utc=_fmt_utc(ts)))\n"
                "        if len(buf) == sink.MAX_BATCH:\n"
                "            written += sink.write_batch(buf); batches += 1; buf = []\n"
                "    if buf:\n"
                "        written += sink.write_batch(buf); batches += 1\n"
                "    return {'written': written, 'batches': batches, 'duplicates': dups, 'dead_lettered': dlq}\n"
            ),
        },
        "STITCH2_resume_half_built": {
            "workflow_engine.py": (
                "from typing import Any, Callable, Dict, List, Optional, Tuple\n"
                "from audit_log import AuditLog\n\n"
                "class TransitionError(Exception):\n"
                "    pass\n\n"
                "class WorkflowEngine:\n"
                "    def __init__(self, initial_state: str, audit: Optional[AuditLog] = None):\n"
                "        self._state = initial_state\n"
                "        self.audit = audit if audit is not None else AuditLog()\n"
                "        self._transitions: Dict[Tuple[str, str], List[Tuple[str, Optional[Callable[[Dict[str, Any]], bool]]]]] = {}\n"
                "        self._before_hooks = []\n"
                "        self._after_hooks = []\n"
                "        self._history = []\n"
                "    @property\n"
                "    def state(self) -> str: return self._state\n"
                "    def register_hook(self, phase: str, fn) -> None:\n"
                "        if phase == 'before': self._before_hooks.append(fn)\n"
                "        elif phase == 'after': self._after_hooks.append(fn)\n"
                "        else: raise ValueError(f'unknown phase: {phase}')\n"
                "    def add_transition(self, src: str, event: str, dst: str, guard=None) -> None:\n"
                "        self._transitions.setdefault((src, event), []).append((dst, guard))\n"
                "    def trigger(self, event: str, ctx: Optional[Dict[str, Any]] = None) -> str:\n"
                "        c = {} if ctx is None else ctx\n"
                "        src = self._state\n"
                "        dst = None\n"
                "        for cand_dst, guard in self._transitions.get((src, event), []):\n"
                "            if guard is None or bool(guard(c)):\n"
                "                dst = cand_dst; break\n"
                "        if dst is None:\n"
                "            self.audit.record('rejected', src, src, event, meta='no_matching_transition')\n"
                "            raise TransitionError(f'no transition for ({src}, {event})')\n"
                "        for h in self._before_hooks:\n"
                "            try:\n"
                "                h(src, dst, event, c)\n"
                "            except Exception as exc:\n"
                "                self.audit.record('aborted', src, dst, event, meta=str(exc))\n"
                "                raise\n"
                "        self._state = dst\n"
                "        self._history.append((src, dst, event))\n"
                "        self.audit.record('transition', src, dst, event, meta=dict(c))\n"
                "        for h in self._after_hooks:\n"
                "            h(src, dst, event, c)\n"
                "        return self._state\n"
                "    def rollback_last(self) -> str:\n"
                "        if not self._history:\n"
                "            raise TransitionError('nothing to rollback')\n"
                "        prev_s, curr_s, ev = self._history.pop()\n"
                "        self._state = prev_s\n"
                "        self.audit.record('rollback', curr_s, prev_s, ev)\n"
                "        return self._state\n"
            ),
        },
        "STITCH3_multi_file_feature": {
            "store.py": (
                "from typing import Dict, List, Optional\n"
                "from models import Task\n\n"
                "class TaskStore:\n"
                "    def __init__(self):\n"
                "        self._tasks: Dict[str, Task] = {}\n"
                "        self._seq = 0\n"
                "    def add(self, title: str, priority: int = 0, depends_on: Optional[List[str]] = None) -> Task:\n"
                "        self._seq += 1\n"
                "        t = Task(id=f't{self._seq}', title=title, priority=priority, depends_on=list(depends_on or []))\n"
                "        self._tasks[t.id] = t\n"
                "        return t\n"
                "    def get(self, task_id: str) -> Optional[Task]:\n"
                "        return self._tasks.get(task_id)\n"
                "    def list_all(self) -> List[Task]:\n"
                "        return list(self._tasks.values())\n"
                "    def add_dependency(self, task_id: str, dep_id: str) -> None:\n"
                "        if task_id not in self._tasks: raise KeyError(task_id)\n"
                "        if dep_id not in self._tasks: raise KeyError(dep_id)\n"
                "        t = self._tasks[task_id]\n"
                "        if dep_id not in t.depends_on:\n"
                "            t.depends_on.append(dep_id)\n"
                "    def list_ready(self) -> List[Task]:\n"
                "        out = []\n"
                "        for t in self._tasks.values():\n"
                "            if t.done: continue\n"
                "            if all((d in self._tasks and self._tasks[d].done) for d in t.depends_on):\n"
                "                out.append(t)\n"
                "        out.sort(key=lambda x: (-x.priority, x.id))\n"
                "        return out\n"
            ),
            "service.py": (
                "from typing import List, Optional\n"
                "from models import Task\n"
                "from store import TaskStore\n\n"
                "class DependencyError(ValueError):\n"
                "    pass\n\n"
                "class TaskService:\n"
                "    def __init__(self, store: TaskStore):\n"
                "        self.store = store\n"
                "    def create_task(self, title: str, priority: int = 0, depends_on: Optional[List[str]] = None) -> Task:\n"
                "        deps = list(depends_on or [])\n"
                "        for d in deps:\n"
                "            if self.store.get(d) is None:\n"
                "                raise DependencyError(f'unknown dep: {d}')\n"
                "        return self.store.add(title, priority=priority, depends_on=deps)\n"
                "    def link_dependency(self, task_id: str, dep_id: str) -> None:\n"
                "        if self.store.get(task_id) is None: raise KeyError(task_id)\n"
                "        if self.store.get(dep_id) is None: raise KeyError(dep_id)\n"
                "        if task_id == dep_id: raise DependencyError('self cycle')\n"
                "        stack = [dep_id]; seen = set()\n"
                "        while stack:\n"
                "            cur = stack.pop()\n"
                "            if cur == task_id: raise DependencyError('cycle detected')\n"
                "            if cur in seen: continue\n"
                "            seen.add(cur)\n"
                "            ct = self.store.get(cur)\n"
                "            if ct: stack.extend(ct.depends_on)\n"
                "        self.store.add_dependency(task_id, dep_id)\n"
                "    def complete_task(self, task_id: str) -> Task:\n"
                "        t = self.store.get(task_id)\n"
                "        if t is None: raise KeyError(task_id)\n"
                "        for d in t.depends_on:\n"
                "            dt = self.store.get(d)\n"
                "            if dt is None or not dt.done:\n"
                "                raise DependencyError(f'blocked by {d}')\n"
                "        t.done = True\n"
                "        return t\n"
                "    def next_runnable(self) -> List[Task]:\n"
                "        return self.store.list_ready()\n"
            ),
        },
        "STITCH4_surgical_refactor": {
            "limiter.py": (
                "from collections import deque\n"
                "from typing import Deque, Dict, Optional, Tuple\n\n"
                "class RateLimiter:\n"
                "    def __init__(self, limit: int = 3, window_s: float = 10.0):\n"
                "        self.limit = limit\n"
                "        self.window_s = window_s\n"
                "        self._logs: Dict[str, Deque[float]] = {}\n"
                "        self._quotas: Dict[str, Tuple[int, float]] = {}\n"
                "        self._stats: Dict[str, Dict[str, int]] = {}\n"
                "    def _quota(self, cid: str) -> Tuple[int, float]:\n"
                "        return self._quotas.get(cid, (self.limit, self.window_s))\n"
                "    def _prune(self, cid: str, now: float, win: float) -> Deque[float]:\n"
                "        q = self._logs.setdefault(cid, deque())\n"
                "        cutoff = now - win\n"
                "        while q and q[0] <= cutoff:\n"
                "            q.popleft()\n"
                "        return q\n"
                "    def set_quota(self, client_id: str, limit: int, window_s: Optional[float] = None) -> None:\n"
                "        w = self.window_s if window_s is None else window_s\n"
                "        if limit < 0 or w <= 0:\n"
                "            raise ValueError('invalid quota')\n"
                "        self._quotas[client_id] = (limit, w)\n"
                "    def allow(self, client_id: str, now: float) -> bool:\n"
                "        lim, win = self._quota(client_id)\n"
                "        q = self._prune(client_id, now, win)\n"
                "        st = self._stats.setdefault(client_id, {'allowed': 0, 'denied': 0})\n"
                "        if len(q) < lim:\n"
                "            q.append(now); st['allowed'] += 1; return True\n"
                "        st['denied'] += 1; return False\n"
                "    def remaining(self, client_id: str, now: float) -> int:\n"
                "        lim, win = self._quota(client_id)\n"
                "        q = self._prune(client_id, now, win)\n"
                "        return max(0, lim - len(q))\n"
                "    def stats(self, client_id: str) -> Dict[str, int]:\n"
                "        return dict(self._stats.get(client_id, {'allowed': 0, 'denied': 0}))\n"
                "    def reset(self, client_id: Optional[str] = None) -> None:\n"
                "        if client_id is None:\n"
                "            self._logs.clear(); self._stats.clear()\n"
                "        else:\n"
                "            self._logs.pop(client_id, None); self._stats.pop(client_id, None)\n"
            ),
        },
        "STITCH5_merge_branches": {
            "config_loader.py": (
                "import os, re\n"
                "from typing import Any, Dict, Optional\n\n"
                "ENV_RE = re.compile(r'\\$\\{([A-Za-z_][A-Za-z0-9_]*)(?::([^}]*))?\\}')\n\n"
                "class ConfigError(ValueError):\n"
                "    pass\n\n"
                "def deep_merge(base: dict, override: dict) -> dict:\n"
                "    out = {k: (deep_merge(v, {}) if isinstance(v, dict) else v) for k, v in base.items()}\n"
                "    for k, v in override.items():\n"
                "        if k in out and isinstance(out[k], dict) and isinstance(v, dict):\n"
                "            out[k] = deep_merge(out[k], v)\n"
                "        else:\n"
                "            out[k] = deep_merge(v, {}) if isinstance(v, dict) else v\n"
                "    return out\n\n"
                "def resolve_env(obj: Any, env: Optional[Dict[str, str]] = None) -> Any:\n"
                "    env = os.environ if env is None else env\n"
                "    if isinstance(obj, dict): return {k: resolve_env(v, env) for k, v in obj.items()}\n"
                "    if isinstance(obj, list): return [resolve_env(x, env) for x in obj]\n"
                "    if isinstance(obj, str):\n"
                "        def _rep(m):\n"
                "            var, default = m.group(1), m.group(2)\n"
                "            if var in env: return str(env[var])\n"
                "            if default is not None: return default\n"
                "            raise KeyError(f'missing env var: {var}')\n"
                "        return ENV_RE.sub(_rep, obj)\n"
                "    return obj\n\n"
                "def _coerce(val: Any, typ: type) -> Any:\n"
                "    if typ is bool:\n"
                "        if isinstance(val, bool): return val\n"
                "        if isinstance(val, str):\n"
                "            lv = val.strip().lower()\n"
                "            if lv in ('true', '1', 'yes'): return True\n"
                "            if lv in ('false', '0', 'no'): return False\n"
                "        raise ConfigError(f'invalid bool: {val!r}')\n"
                "    if typ is int:\n"
                "        if isinstance(val, bool): raise ConfigError('bool not int')\n"
                "        try: return int(val)\n"
                "        except Exception as e: raise ConfigError(str(e))\n"
                "    if typ is float:\n"
                "        if isinstance(val, bool): raise ConfigError('bool not float')\n"
                "        try: return float(val)\n"
                "        except Exception as e: raise ConfigError(str(e))\n"
                "    if typ is str:\n"
                "        return str(val)\n"
                "    raise ConfigError(f'unsupported type: {typ}')\n\n"
                "def validate_config(cfg: dict, schema: dict, strict: bool = False) -> dict:\n"
                "    if not isinstance(cfg, dict): raise ConfigError('expected dict')\n"
                "    out = {}\n"
                "    if strict:\n"
                "        extra = set(cfg.keys()) - set(schema.keys())\n"
                "        if extra: raise ConfigError(f'unknown keys: {extra}')\n"
                "    for k, spec in schema.items():\n"
                "        if k not in cfg: raise ConfigError(f'missing key: {k}')\n"
                "        if isinstance(spec, dict):\n"
                "            out[k] = validate_config(cfg[k], spec, strict=strict)\n"
                "        else:\n"
                "            out[k] = _coerce(cfg[k], spec)\n"
                "    if not strict:\n"
                "        for k, v in cfg.items():\n"
                "            if k not in out: out[k] = v\n"
                "    return out\n\n"
                "def load_config(defaults: dict, overrides: Optional[dict] = None, schema: Optional[dict] = None, env: Optional[dict] = None, strict: bool = False) -> dict:\n"
                "    merged = deep_merge(defaults, overrides or {})\n"
                "    try:\n"
                "        resolved = resolve_env(merged, env=env)\n"
                "    except KeyError as e:\n"
                "        raise ConfigError(str(e))\n"
                "    if schema is not None:\n"
                "        return validate_config(resolved, schema, strict=strict)\n"
                "    return resolved\n"
            ),
        },
    }
    kv_t3 = {
        "mini_kv/engine.py": (
            "import time\n"
            "from typing import Any, Callable, Dict, List, Optional, Tuple\n"
            "from mini_kv.storage import DiskWAL\n\n"
            "_DEL = object()\n\n"
            "class TransactionError(RuntimeError):\n"
            "    pass\n\n"
            "class KVEngine:\n"
            "    def __init__(self, wal: DiskWAL, clock: Callable[[], float] = time.time):\n"
            "        self.wal = wal\n"
            "        self._clock = clock\n"
            "        self._data: Dict[str, Tuple[Any, Optional[float]]] = {}\n"
            "        self._in_tx = False\n"
            "        self._staged: Dict[str, Any] = {}\n"
            "        self._recover()\n"
            "    def _apply_rec(self, rec: Dict[str, Any]) -> None:\n"
            "        op = rec.get('op')\n"
            "        if op == 'set':\n"
            "            self._data[rec['key']] = (rec['val'], rec.get('expires_at'))\n"
            "        elif op == 'del':\n"
            "            self._data.pop(rec['key'], None)\n"
            "        elif op == 'tx':\n"
            "            for sub in rec.get('ops', []):\n"
            "                self._apply_rec(sub)\n"
            "    def _recover(self) -> None:\n"
            "        for rec in self.wal.replay():\n"
            "            self._apply_rec(rec)\n"
            "    def _is_expired(self, exp: Optional[float]) -> bool:\n"
            "        return exp is not None and self._clock() >= exp\n"
            "    def begin(self) -> None:\n"
            "        if self._in_tx: raise TransactionError('already in tx')\n"
            "        self._in_tx = True; self._staged = {}\n"
            "    def rollback(self) -> None:\n"
            "        if not self._in_tx: raise TransactionError('not in tx')\n"
            "        self._in_tx = False; self._staged = {}\n"
            "    def commit(self) -> None:\n"
            "        if not self._in_tx: raise TransactionError('not in tx')\n"
            "        ops = []\n"
            "        for k, v in self._staged.items():\n"
            "            if v is _DEL: ops.append({'op': 'del', 'key': k})\n"
            "            else: ops.append({'op': 'set', 'key': k, 'val': v[0], 'expires_at': v[1]})\n"
            "        if ops:\n"
            "            self.wal.append({'op': 'tx', 'ops': ops})\n"
            "            for op in ops: self._apply_rec(op)\n"
            "        self._in_tx = False; self._staged = {}\n"
            "    def set(self, key: str, value: Any, ttl_s: Optional[float] = None) -> None:\n"
            "        exp = (self._clock() + float(ttl_s)) if ttl_s is not None else None\n"
            "        if self._in_tx:\n"
            "            self._staged[key] = (value, exp)\n"
            "        else:\n"
            "            self.wal.append({'op': 'set', 'key': key, 'val': value, 'expires_at': exp})\n"
            "            self._data[key] = (value, exp)\n"
            "    def get(self, key: str, default: Any = None) -> Any:\n"
            "        if self._in_tx and key in self._staged:\n"
            "            v = self._staged[key]\n"
            "            if v is _DEL or self._is_expired(v[1]): return default\n"
            "            return v[0]\n"
            "        entry = self._data.get(key)\n"
            "        if entry is None or self._is_expired(entry[1]): return default\n"
            "        return entry[0]\n"
            "    def delete(self, key: str) -> bool:\n"
            "        if self.get(key, _DEL) is _DEL:\n"
            "            return False\n"
            "        if self._in_tx:\n"
            "            self._staged[key] = _DEL\n"
            "        else:\n"
            "            self.wal.append({'op': 'del', 'key': key})\n"
            "            self._data.pop(key, None)\n"
            "        return True\n"
            "    def keys(self) -> List[str]:\n"
            "        out = set()\n"
            "        for k, (_, exp) in self._data.items():\n"
            "            if not self._is_expired(exp): out.add(k)\n"
            "        if self._in_tx:\n"
            "            for k, v in self._staged.items():\n"
            "                if v is _DEL or self._is_expired(v[1]): out.discard(k)\n"
            "                else: out.add(k)\n"
            "        return sorted(out)\n"
            "    def compact(self) -> int:\n"
            "        if self._in_tx: raise TransactionError('cannot compact in tx')\n"
            "        live = {}\n"
            "        recs = []\n"
            "        for k, (val, exp) in self._data.items():\n"
            "            if not self._is_expired(exp):\n"
            "                live[k] = (val, exp)\n"
            "                recs.append({'op': 'set', 'key': k, 'val': val, 'expires_at': exp})\n"
            "        self._data = live\n"
            "        self.wal.rewrite(recs)\n"
            "        return len(live)\n"
        ),
    }

    all_ok = True
    for p in STITCH_PROBES:
        ok, cat, det = verify_project_files(p["base_files"], p["target_files"], refs[p["id"]], p["regression_tests"], p["feature_tests"])
        print(f"  [SELF-TEST {'PASS' if ok else 'FAIL'}] {p['id']:28s} | {cat}: {det}")
        all_ok = all_ok and ok
    for tid, tests in [("CONT_T1_base_repo", CONT_T1_TESTS), ("CONT_T2_transactions", CONT_T1_TESTS + "\n" + CONT_T2_TESTS), ("CONT_T3_ttl_and_compaction", CONT_T1_TESTS + "\n" + CONT_T2_TESTS + "\n" + CONT_T3_TESTS)]:
        ok, cat, det = verify_project_files(MINI_KV_BASE_FILES, ["mini_kv/engine.py"], kv_t3, "", tests)
        print(f"  [SELF-TEST {'PASS' if ok else 'FAIL'}] {tid:28s} | {cat}: {det}")
        all_ok = all_ok and ok
    print(f"=== SELF-TEST RESULT: {'8/8 ALL PASS' if all_ok else 'FAILED'} ===")
    return all_ok


# ---------------------------------------------------------------------------
# Full Live Local RTX 5000 Evaluation Runner
# ---------------------------------------------------------------------------
def run_eval(tag: str, loop_path: Optional[str], wsp_path: Optional[str], max_ctx: int = 16384, out_json: Optional[str] = None, with_guards: bool = False) -> Dict[str, Any]:
    gpu_st = ensure_clean_gpu(min_free_mib=13500, kill_stale=True)
    print(f"=== CODE STITCHING & CONTINUATION BENCH ({tag}) | free={gpu_st.get('free_mib')} MiB | temp={gpu_st.get('temp_c')}C ===", flush=True)

    spec = importlib.util.spec_from_loader(
        "inkling_launcher",
        importlib.machinery.SourceFileLoader("inkling_launcher", os.path.join(os.environ.get('WSP_AI_ROOT', str(_home_nw / 'Workspace' / 'Research')), 'harness/dsh/inkling_launcher.pyw')),
    )
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)

    orig_write = launcher.write_q4_cfg
    def _patched_write(ctx):
        orig_write(ctx)
        cfg = json.load(open(launcher.Q4_CFG, encoding="utf-8"))
        for k in ("args", "args_written"):
            a = cfg.get(k, [])
            if loop_path and "--loop-adapter" in a:
                a[a.index("--loop-adapter") + 1] = loop_path
            if wsp_path and "--wsp-bundle" in a:
                a[a.index("--wsp-bundle") + 1] = wsp_path
            if "--max-ctx" in a:
                a[a.index("--max-ctx") + 1] = str(max_ctx)
        if loop_path:
            cfg["qwen4_loop"] = loop_path
        json.dump(cfg, open(launcher.Q4_CFG, "w", encoding="utf-8"), indent=1)
    launcher.write_q4_cfg = _patched_write

    srv = launcher.start_relay()
    sg = SpeedGuard(min_tps=4.5, max_vram_mib=15900, max_consecutive_slow=2)
    rows: List[Dict[str, Any]] = []
    t_all = time.time()
    try:
        launcher.stop_inkling()
        launcher.state["active_model"] = "qwen4-35b-a3b-balanced"
        launcher.state["qwen4_loop_passes"] = 2
        launcher.state["adaptive_loop"] = False
        launcher.state["adaptive_metacog"] = True
        launcher.state["adaptive_formatting"] = True
        launcher.state["wsp_in_loop"] = True
        launcher.state["whitematter_on"] = True
        launcher.state["two_pass_verify"] = True
        launcher.state["dead_end_pruning"] = True
        launcher.state["unlimited_thinking"] = True
        launcher.start_qwen4(max_ctx)

        # Part A: 5 Single-Turn Code Stitching Probes
        for prb in STITCH_PROBES:
            t0 = time.time()
            wall_to = False
            try:
                content, reason, ttft, tps, nch, wall_to = stream_chat_split(
                    "qwen4-35b-a3b-balanced",
                    [{"role": "user", "content": prb["prompt"]}],
                    max_tokens=4096,
                    reasoning_effort="high",
                    temperature=0.0,
                    max_wall_s=240.0,
                )
                ext = extract_project_files(content, reason, prb["target_files"])
                ok, cat, det = verify_project_files(
                    prb["base_files"], prb["target_files"], ext, prb["regression_tests"], prb["feature_tests"]
                )
                if not ok and wall_to and cat in ("NO_CODE", "MISSING_FILE", "SYNTAX_ERROR"):
                    cat = "WALL_TIMEOUT"
                    det = f"hit 240s wall cap ({nch} chunks, {len(reason)}r/{len(content)}c): {det}"
            except Exception as e:
                content, reason, ttft, tps, nch = "", "", 0.0, 0.0, 0
                ext, ok, cat, det = {}, False, "RUNTIME_ERR", str(e)
            dt = round(time.time() - t0, 1)
            div = detect_thought_divergence(reason + "\n" + content, elapsed_s=dt)
            sg.record(prb["id"], tps, nch)
            row = {
                "id": prb["id"], "cat": prb["cat"], "ok": ok, "fail_cat": cat, "detail": det[:260],
                "dt_s": dt, "ttft_ms": ttft, "tps": tps, "chunks": nch, "wall_timeout": wall_to,
                "content_len": len(content), "reason_len": len(reason),
                "extracted_files": {k: len(v.splitlines()) for k, v in ext.items()},
                "divergence": div.get("kind", "clean"),
                "content_tail": content[-600:],
                "reason_tail": reason[-600:],
            }
            rows.append(row)
            print(
                f"  [{'PASS' if ok else 'FAIL'}] {prb['id']:28s} | {dt:5.1f}s | {tps:4.1f} tok/s | "
                f"files={row['extracted_files']} | div={row['divergence']:12s} | {cat}: {det[:95]}",
                flush=True,
            )

        # Part B: True 3-Turn Stateful Continuation Chain (Turn 2 builds on Turn 1's actual output; Turn 3 builds on Turn 2's!)
        history: List[Dict[str, str]] = []
        turn_tests = [
            ("", CONT_T1_TESTS),
            (CONT_T1_TESTS, CONT_T2_TESTS),
            (CONT_T1_TESTS + "\n" + CONT_T2_TESTS, CONT_T3_TESTS),
        ]
        for tidx, ((pid, prompt_txt), (reg_t, feat_t)) in enumerate(zip(CONT_PROMPTS, turn_tests)):
            history.append({"role": "user", "content": prompt_txt})
            t0 = time.time()
            wall_to = False
            try:
                content, reason, ttft, tps, nch, wall_to = stream_chat_split(
                    "qwen4-35b-a3b-balanced",
                    history,
                    max_tokens=4096,
                    reasoning_effort="high",
                    temperature=0.0,
                    max_wall_s=240.0,
                )
                ext = extract_project_files(content, reason, ["mini_kv/engine.py"])
                ok, cat, det = verify_project_files(MINI_KV_BASE_FILES, ["mini_kv/engine.py"], ext, reg_t, feat_t)
                if not ok and wall_to and cat in ("NO_CODE", "MISSING_FILE", "SYNTAX_ERROR"):
                    cat = "WALL_TIMEOUT"
                    det = f"hit 240s wall cap ({nch} chunks, {len(reason)}r/{len(content)}c): {det}"
            except Exception as e:
                content, reason, ttft, tps, nch = "", "", 0.0, 0.0, 0
                ext, ok, cat, det = {}, False, "RUNTIME_ERR", str(e)
            dt = round(time.time() - t0, 1)
            div = detect_thought_divergence(reason + "\n" + content, elapsed_s=dt)
            sg.record(pid, tps, nch)
            # Feed the model's ACTUAL extracted file (or raw content) back as assistant history for the next turn!
            if "mini_kv/engine.py" in ext:
                hist_reply = f"```python\n# FILE: mini_kv/engine.py\n{ext['mini_kv/engine.py']}\n```"
            else:
                hist_reply = content[:6000] if content else "(no code produced)"
            history.append({"role": "assistant", "content": hist_reply})
            row = {
                "id": pid, "cat": f"cont_turn{tidx+1}", "ok": ok, "fail_cat": cat, "detail": det[:260],
                "dt_s": dt, "ttft_ms": ttft, "tps": tps, "chunks": nch, "wall_timeout": wall_to,
                "content_len": len(content), "reason_len": len(reason),
                "extracted_files": {k: len(v.splitlines()) for k, v in ext.items()},
                "divergence": div.get("kind", "clean"),
                "code_snapshot": ext.get("mini_kv/engine.py", "")[:1400],
                "content_tail": content[-600:],
                "reason_tail": reason[-600:],
            }
            rows.append(row)
            print(
                f"  [{'PASS' if ok else 'FAIL'}] {pid:28s} | {dt:5.1f}s | {tps:4.1f} tok/s | "
                f"files={row['extracted_files']} | div={row['divergence']:12s} | {cat}: {det[:95]}",
                flush=True,
            )

        guard_rows: List[Dict[str, Any]] = []
        if with_guards:
            from wsp_stress_bench_v2 import PROBES_V2
            v2_by_id = {p["id"]: p for p in PROBES_V2}
            for gid in ("A1_anchors", "A2_exact_arith", "R2_monty_4door", "B1_wc_cashflow", "C3_expr_parser"):
                gp = v2_by_id[gid]
                t0 = time.time()
                try:
                    c_g, r_g, tt_g, tps_g, nch_g, _ = stream_chat_split(
                        "qwen4-35b-a3b-balanced",
                        [{"role": "user", "content": gp["prompt"]}],
                        max_tokens=gp["max_tok"],
                        reasoning_effort=gp["effort"],
                        temperature=0.0,
                        max_wall_s=240.0,
                    )
                    ok_g = bool(gp["verify"]((r_g + "\n" + c_g) if c_g else r_g))
                except Exception as e:
                    c_g, r_g, tt_g, tps_g, nch_g, ok_g = "", f"ERR: {e}", 0.0, 0.0, 0, False
                dt_g = round(time.time() - t0, 1)
                guard_rows.append({"id": gid, "ok": ok_g, "dt_s": dt_g, "tps": tps_g, "chunks": nch_g})
                print(f"  [GUARD {'PASS' if ok_g else 'FAIL'}] {gid:24s} | {dt_g:5.1f}s | {tps_g:4.1f} tok/s | chunks={nch_g}", flush=True)

        stitch_ok = sum(1 for r in rows[:5] if r["ok"])
        cont_ok = sum(1 for r in rows[5:] if r["ok"])
        tot_ok = stitch_ok + cont_ok
        tot_s = round(time.time() - t_all, 1)
        fail_cats: Dict[str, int] = {}
        for r in rows:
            if not r["ok"]:
                fail_cats[r["fail_cat"]] = fail_cats.get(r["fail_cat"], 0) + 1
        summary = {
            "tag": tag,
            "score": tot_ok,
            "max_score": len(rows),
            "stitch_score": f"{stitch_ok}/5",
            "continuation_score": f"{cont_ok}/3",
            "guards_score": f"{sum(1 for g in guard_rows if g['ok'])}/{len(guard_rows)}" if guard_rows else None,
            "guards": guard_rows,
            "total_s": tot_s,
            "failure_categories": fail_cats,
            "loop_path": loop_path or "active_default",
            "wsp_path": wsp_path or "active_default",
            "rows": rows,
        }
        out_p = out_json or os.path.join(Q4_LEDGER, f"stitch_project_bench_{tag}.json")
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        g_msg = f" | Guards={summary['guards_score']}" if guard_rows else ""
        print(
            f"\n=== SUMMARY [{tag}]: {tot_ok}/{len(rows)} "
            f"(Stitch={stitch_ok}/5, 3-Turn Cont={cont_ok}/3{g_msg}) in {tot_s}s | fails={fail_cats} | saved -> {out_p} ===",
            flush=True,
        )
        return summary
    finally:
        srv.shutdown()
        launcher.stop_inkling()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true", help="Verify all 8 test suites using reference implementations (no GPU).")
    ap.add_argument("--tag", default="baseline_c7")
    ap.add_argument("--loop", default=None)
    ap.add_argument("--wsp", default=None)
    ap.add_argument("--max-ctx", type=int, default=16384)
    ap.add_argument("--out", default=None)
    ap.add_argument("--with-guards", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        sys.exit(0 if run_self_test() else 1)
    run_eval(args.tag, args.loop, args.wsp, max_ctx=args.max_ctx, out_json=args.out, with_guards=args.with_guards)
