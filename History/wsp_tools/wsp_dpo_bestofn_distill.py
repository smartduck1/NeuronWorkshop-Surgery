#!/usr/bin/env python3
"""Verifier-Guided Best-of-N Thinking Distillation + Contrastive DPO Pair Builder (`wsp_dpo_bestofn_distill.py`):
  - Runs Best-of-N (default N=4, T=0.65) on hard coding, reasoning, accounting, and science lessons
    using EITHER `qwen4-35b-a3b-balanced` (as Teacher!) OR `inkling-2-mini-sq-10` (self-distillation).
  - Programmatically verifies every sample (Python execution, exact double-entry math, regex `FINAL:`).
  - Pass-2 Expert Refiner cleans winning traces into crisp `<think>Invariant -> Derivation -> Verification</think>`.
  - Exports BOTH:
      1. `bestofn_sft_elevated.jsonl` (high-level SFT training data for `wsp_joint_v3_train.py --thinking-lessons`)
      2. `bestofn_dpo_pairs.jsonl` (`{prompt, chosen, rejected}` contrastive DPO pairs whenever a lesson has both a verified winner AND a failed attempt!)
"""

from pathlib import Path as _NPath
import sys as _ns
_home_nw=_NPath(__file__).resolve().parents[2]
_ns.path.insert(0,str(_home_nw/"NeuronWorkshop"))
from workshop_core import advanced as _nw
from workshop_core.terms import require_agreement as _agreement
_ns.path[:0]=[str(_home_nw/"History"),str(_home_nw/"History"/"wsp_tools")]
if __name__=="__main__":
    _agreement()

import argparse
import importlib.machinery
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from typing import Any, Dict, List

WSP_DIR = os.path.dirname(os.path.abspath(__file__))
if WSP_DIR not in sys.path:
    sys.path.insert(0, WSP_DIR)
from wsp_thinking_lessons import LESSONS, _elevate_thinking_pass2


def _stream(model: str, messages: list, temp: float = 0.65, max_tokens: int = 560) -> str:
    req = urllib.request.Request(
        "http://127.0.0.1:8089/v1/chat/completions",
        data=json.dumps({
            "model": model,
            "temperature": temp,
            "max_tokens": max_tokens,
            "stream": True,
            "messages": messages,
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    out = []
    with urllib.request.urlopen(req, timeout=240) as r:
        for raw in r:
            s = raw.decode("utf-8", errors="replace").strip()
            if s.startswith("data: ") and s[6:].strip() != "[DONE]":
                try:
                    d = (json.loads(s[6:])["choices"][0].get("delta") or {})
                    out.append(d.get("content") or "")
                except Exception:
                    pass
    return "".join(out).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen4-35b-a3b-balanced", choices=["qwen4-35b-a3b-balanced", "inkling-2-mini-sq-10"])
    ap.add_argument("--best-of-n", type=int, default=4)
    ap.add_argument("--temp", type=float, default=0.65)
    ap.add_argument("--out-prefix", default=os.path.join(WSP_DIR, "bestofn"))
    args = ap.parse_args()

    spec = importlib.util.spec_from_loader(
        "inkling_launcher",
        importlib.machinery.SourceFileLoader("inkling_launcher", os.path.join(os.environ.get('WSP_AI_ROOT', str(_home_nw / 'Workspace' / 'Research')), 'harness/dsh/inkling_launcher.pyw')),
    )
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    launcher.stop_inkling()
    launcher.state["active_model"] = args.model
    launcher.state["wsp_in_loop"] = True
    launcher.state["two_pass_verify"] = True
    launcher.state["preread_enabled"] = False
    srv = launcher.start_relay()

    sft_rows: List[Dict[str, Any]] = []
    dpo_pairs: List[Dict[str, Any]] = []
    t0 = time.time()
    try:
        if args.model == "qwen4-35b-a3b-balanced":
            launcher.start_qwen4(16384)
        else:
            launcher.start_inkling(16384)
        primer = open(os.path.join(os.environ.get('WSP_AI_ROOT', str(_home_nw / 'Workspace' / 'Research')), 'harness/toolkit/THINKING_PRIMER.md'), encoding="utf-8").read().strip()

        print(f"=== BEST-OF-{args.best_of_n} VERIFIER-GUIDED DISTILLATION ({args.model}) ===", flush=True)
        for les in LESSONS:
            winners, losers = [], []
            for k in range(args.best_of_n):
                tmp = 0.0 if k == 0 else args.temp
                ans = _stream(args.model, [{"role": "system", "content": primer}, {"role": "user", "content": les["prompt"]}], temp=tmp)
                if les["verify"](ans):
                    winners.append(ans)
                else:
                    losers.append(ans)
            if winners:
                # Pick shortest verified winner, elevate via Pass-2 refiner, re-verify!
                best_p1 = min(winners, key=len)
                p2 = _elevate_thinking_pass2(les, best_p1)
                p2_ok = les["verify"](p2) and "<think>" in p2
                chosen = p2 if p2_ok else best_p1
                sft_rows.append({
                    "id": les["id"],
                    "domain": les["domain"],
                    "teacher": args.model,
                    "prompt": les["prompt"],
                    "elevated_thinking": chosen,
                    "pass2_elevated": p2_ok,
                    "pass_rate": f"{len(winners)}/{args.best_of_n}",
                })
                for bad in losers[:2]:
                    dpo_pairs.append({
                        "id": les["id"],
                        "domain": les["domain"],
                        "prompt": les["prompt"],
                        "chosen": chosen,
                        "rejected": bad,
                    })
                print(f"  [WIN {len(winners)}/{args.best_of_n}] {les['id']:26s} | p2_elev={p2_ok} | dpo_pairs+={min(2, len(losers))}", flush=True)
            else:
                print(f"  [0/{args.best_of_n} FAIL] {les['id']:26s}", flush=True)

        sft_path = f"{args.out_prefix}_sft_elevated.jsonl"
        dpo_path = f"{args.out_prefix}_dpo_pairs.jsonl"
        with open(sft_path, "w", encoding="utf-8") as f:
            for r in sft_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        with open(dpo_path, "w", encoding="utf-8") as f:
            for r in dpo_pairs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"\n[DONE] SFT={len(sft_rows)} ({sft_path}) | DPO pairs={len(dpo_pairs)} ({dpo_path}) in {time.time()-t0:.1f}s", flush=True)
    finally:
        launcher.state["temperature"] = 0.7
        launcher.state["preread_enabled"] = True
        launcher.state["context"] = 131072
        launcher.save_settings()
        launcher.patch_harness(131072)
        srv.shutdown()
        launcher.stop_inkling()


if __name__ == "__main__":
    main()
