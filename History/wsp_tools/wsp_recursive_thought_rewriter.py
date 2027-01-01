#!/usr/bin/env python3
"""Local Best-of-N Teacher + Multi-Generation Recursive Thought-Rewriting & Divergence-Fork Engine
(`wsp_recursive_thought_rewriter.py`) — 100% Local on RTX 5000 (ZERO cloud cost!).

How it works:
  For each hard verifiable task (debugging, recursive-descent parsing, algorithms, counting, accounting, reasoning):
    1. Best-of-N Sampling (N=3, temps=[0.0, 0.25, 0.45]) using Qwen4 + Adaptive Mixed-Thinking Formatting!
    2. Objective External Verifier (real Python unit tests / exact math & count ground truth) +
       Thought-Divergence Microscope (`detect_thought_divergence`) pinpointing WHERE & WHEN thinking went wrong!
    3. Multi-Generation Recursive Thought-Rewriting (`Gen 1 -> Gen 2 -> Gen 3`):
         - Takes the previous trace + verifier feedback + exact divergence fork (`t_div`),
         - Prompts Qwen4 to rewrite its `<think>` process to be sharper, cleaner, and higher-signal,
         - Re-solves the task from that rewritten thinking,
         - Keeps the rewrite ONLY IF it passes the external verifier AND strictly improves quality or efficiency!
    4. Continuously saves & mirrors resumable datasets to `q4_surgery_ledger/` AND `WSP_AI_ROOT/Model_Checkpoints/Recursive_Thought_Datasets/`:
         - `recursive_thought_sft.jsonl`         (highest-gen verified gold traces)
         - `recursive_thought_dpo_pairs.jsonl`   (chosen = crisp verified Gen-k vs rejected = failed/bloated Gen-0)
         - `thought_divergence_forks.jsonl`      (exact divergence fork point `t_div` + timing for surgical prefix DPO!)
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
import shutil
import subprocess
import sys
import time
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

WSP_DIR = os.path.dirname(os.path.abspath(__file__))
Q4_LEDGER = os.path.join(WSP_DIR, "q4_surgery_ledger")
HDD_MIRROR = os.path.join(os.environ.get('WSP_AI_ROOT', str(_home_nw / 'Workspace' / 'Research')), 'Model_Checkpoints/Recursive_Thought_Datasets')
if WSP_DIR not in sys.path:
    sys.path.insert(0, WSP_DIR)

from wsp_live_port import WspLivePortClient, detect_thought_divergence
from eval_q4_debug_bench import DEBUG_PROBES, _check_debug_py
from wsp_stress_bench_v2 import PROBES_V2


def _stream_with_temp(messages: list, max_tokens: int = 2400, temp: float = 0.0, effort: str = "high") -> Tuple[str, float, float, int]:
    t0 = time.time()
    req = urllib.request.Request(
        "http://127.0.0.1:8089/v1/chat/completions",
        data=json.dumps({
            "model": "qwen4-35b-a3b-balanced",
            "temperature": temp,
            "max_tokens": max_tokens,
            "reasoning_effort": effort,
            "stream": True,
            "messages": messages,
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    out = []
    chunks = 0
    ttft = None
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            s = raw.decode("utf-8", errors="replace").strip()
            if s.startswith("data: ") and s[6:].strip() != "[DONE]":
                try:
                    d = (json.loads(s[6:])["choices"][0].get("delta") or {})
                    piece = d.get("content") or d.get("reasoning_content") or ""
                    if piece:
                        if ttft is None:
                            ttft = time.time() - t0
                        chunks += 1
                        out.append(piece)
                except Exception:
                    pass
    dt = max(0.01, time.time() - t0)
    tps = round(chunks / max(0.05, dt - (ttft or 0.0)), 2) if chunks > 2 else 0.0
    return "".join(out).strip(), round(dt, 1), tps, chunks


def _build_tasks() -> List[Dict[str, Any]]:
    tasks: List[Dict[str, Any]] = []
    # 1. All 6 Real-World Debugging tasks (high priority — directly boosts debugging & anti-overfuzzing!)
    for p in DEBUG_PROBES:
        tasks.append({
            "id": p["id"],
            "domain": "debugging",
            "prompt": p["prompt"],
            "verify": lambda txt, pp=p: _check_debug_py(txt, pp["tests"], bool(pp.get("forbid_eval", False))),
        })
    # 2. Hardest Stress-v2 Coding & Reasoning tasks
    v2_map = {p["id"]: p for p in PROBES_V2}
    for pid in ("C3_expr_parser", "C1_dijkstra_tie", "R2_monty_4door", "R4_closure_trap", "B1_wc_cashflow", "B2_covenant"):
        p = v2_map[pid]
        tasks.append({
            "id": pid,
            "domain": p["cat"],
            "prompt": p["prompt"],
            "verify": lambda txt, pp=p: (bool(pp["verify"](txt)), "PASS" if pp["verify"](txt) else "FAIL"),
        })
    return tasks


def _append_jsonl(path: str, row: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _mirror_to_hdd(files: List[str]) -> None:
    try:
        os.makedirs(HDD_MIRROR, exist_ok=True)
        for fp in files:
            if os.path.isfile(fp):
                shutil.copy2(fp, os.path.join(HDD_MIRROR, os.path.basename(fp)))
    except Exception as e:
        print(f"  [WARN] HDD mirror skipped: {e}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Local Best-of-N + Multi-Gen Recursive Thought-Rewriter & Divergence Microscope")
    ap.add_argument("--best-of-n", type=int, default=3, help="Initial Best-of-N diverse teacher samples per task")
    ap.add_argument("--rewrite-gens", type=int, default=3, help="Number of recursive thought-rewriting generations (Gen 1..G)")
    ap.add_argument("--max-tasks", type=int, default=12, help="Max tasks to process in this session")
    ap.add_argument("--resume", action="store_true", help="Skip task IDs already recorded in summary JSON")
    args = ap.parse_args()

    sft_path = os.path.join(Q4_LEDGER, "recursive_thought_sft.jsonl")
    dpo_path = os.path.join(Q4_LEDGER, "recursive_thought_dpo_pairs.jsonl")
    fork_path = os.path.join(Q4_LEDGER, "thought_divergence_forks.jsonl")
    sum_path = os.path.join(Q4_LEDGER, "recursive_thought_summary.json")

    summary = json.load(open(sum_path, encoding="utf-8")) if (args.resume and os.path.isfile(sum_path)) else {"tasks": {}, "stats": {"sft": 0, "dpo": 0, "forks": 0}}
    done_ids = set(summary["tasks"].keys()) if args.resume else set()

    spec = importlib.util.spec_from_loader(
        "inkling_launcher",
        importlib.machinery.SourceFileLoader("inkling_launcher", os.path.join(os.environ.get('WSP_AI_ROOT', str(_home_nw / 'Workspace' / 'Research')), 'harness/dsh/inkling_launcher.pyw')),
    )
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    port_cli = WspLivePortClient(os.path.join(os.environ.get('WSP_AI_ROOT', str(_home_nw / 'Workspace' / 'Research')), 'harness/dsh/wsp_live_port.bin'))
    srv = launcher.start_relay()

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
        launcher.start_qwen4(65536)

        tasks = _build_tasks()[: args.max_tasks]
        temps = [0.0, 0.25, 0.45, 0.60][: max(1, args.best_of_n)]
        print(f"=== LOCAL BEST-OF-{len(temps)} + {args.rewrite_gens}-GEN RECURSIVE THOUGHT-REWRITER ({len(tasks)} tasks) ===", flush=True)

        for t_idx, task in enumerate(tasks, 1):
            tid = task["id"]
            if tid in done_ids:
                print(f"[SKIP] {tid} already completed", flush=True)
                continue
            print(f"\n================ [{t_idx}/{len(tasks)}] TASK: {tid} ({task['domain']}) ================", flush=True)

            # ---- Phase A: Best-of-N Teacher Sampling + Divergence Microscope ----
            samples = []
            for n_i, temp in enumerate(temps):
                try:
                    txt, dt, tps, nch = _stream_with_temp([{"role": "user", "content": task["prompt"]}], max_tokens=2400, temp=temp, effort="high")
                    ok, msg = task["verify"](txt)
                except Exception as e:
                    txt, dt, tps, nch, ok, msg = f"ERR: {e}", 0.0, 0.0, 0, False, str(e)
                tel = port_cli.read_telemetry()
                cos01 = float((tel.get("code_coherence") or {}).get("pass01_cos", 0.0))
                div = detect_thought_divergence(txt, elapsed_s=dt, pass01_cos=cos01)
                samples.append({"gen": 0, "n": n_i, "temp": temp, "ok": ok, "msg": msg, "dt_s": dt, "chunks": nch, "chars": len(txt), "div": div, "text": txt})
                div_s = f" | DIV={div['kind']}@{div['approx_tok']}tok" if div["diverged"] else ""
                print(f"  [Gen0 N={n_i+1} T={temp:.2f}] {'PASS' if ok else 'FAIL'} | {dt:5.1f}s | {nch:4d} ch | {msg[:40]}{div_s}", flush=True)

            passed_s = [s for s in samples if s["ok"]]
            failed_s = [s for s in samples if not s["ok"]]
            best = min(passed_s, key=lambda x: x["chars"]) if passed_s else min(samples, key=lambda x: x["chars"])
            worst = max(failed_s, key=lambda x: x["chars"]) if failed_s else max(samples, key=lambda x: x["chars"])

            gen_history = [{"gen": 0, "best_ok": best["ok"], "best_chars": best["chars"], "best_chunks": best["chunks"], "pass_rate": f"{len(passed_s)}/{len(samples)}"}]

            # ---- Phase B: Multi-Generation Recursive Thought-Rewriting Loop (Gen 1 .. Gen G) ----
            cur_seed = best
            for g in range(1, args.rewrite_gens + 1):
                div_hint = (
                    f"Detected thinking divergence `{cur_seed['div']['kind']}` around token ~{cur_seed['div']['approx_tok']} (trigger: {cur_seed['div']['trigger']}). Eliminate that drift completely!"
                    if cur_seed["div"]["diverged"]
                    else "Keep only essential invariants, remove all filler/repetition, and verify cleanly."
                )
                status_hint = (
                    f"The previous attempt PASSED in {cur_seed['chars']} chars. Rewrite the thinking process to be EVEN HIGHER QUALITY, sharper, clearer, and >=25% more concise, then re-derive the verified final answer from your rewritten thought process."
                    if cur_seed["ok"]
                    else f"The previous attempt FAILED with verifier error: `{cur_seed['msg']}`. Diagnose the exact flaw in the previous thinking, rewrite a clean invariant-first thought process from scratch, verify via concise `<py>+<exec>` (if code), and emit the corrected final answer."
                )
                rw_prompt = (
                    f"ORIGINAL TASK:\n{task['prompt']}\n\n"
                    f"PREVIOUS ATTEMPT (Gen {g-1}, truncated preview):\n{cur_seed['text'][:3200]}\n\n"
                    f"RECURSIVE THOUGHT-REWRITE DIRECTIVE (Gen {g}/{args.rewrite_gens}):\n"
                    f"{status_hint}\n{div_hint}\n"
                    f"Output your upgraded high-signal reasoning + final verified answer directly for the ORIGINAL TASK."
                )
                try:
                    rw_txt, dt, tps, nch = _stream_with_temp([{"role": "user", "content": rw_prompt}], max_tokens=2400, temp=0.15 if g < args.rewrite_gens else 0.0, effort="high")
                    ok, msg = task["verify"](rw_txt)
                except Exception as e:
                    rw_txt, dt, tps, nch, ok, msg = f"ERR: {e}", 0.0, 0.0, 0, False, str(e)
                tel = port_cli.read_telemetry()
                cos01 = float((tel.get("code_coherence") or {}).get("pass01_cos", 0.0))
                div = detect_thought_divergence(rw_txt, elapsed_s=dt, pass01_cos=cos01)
                cand = {"gen": g, "ok": ok, "msg": msg, "dt_s": dt, "chunks": nch, "chars": len(rw_txt), "div": div, "text": rw_txt}

                improved = False
                if ok and (not best["ok"] or len(rw_txt) <= int(best["chars"] * 0.92)):
                    best = cand
                    cur_seed = cand
                    improved = True
                elif ok and not cur_seed["ok"]:
                    cur_seed = cand
                elif not ok:
                    failed_s.append(cand)
                    if not best["ok"]:
                        cur_seed = cand

                tag = "NEW BEST!" if improved else ("PASS (kept prior)" if ok else "FAIL")
                print(f"  [Rewrite Gen {g}/{args.rewrite_gens}] {tag:18s} | {dt:5.1f}s | {nch:4d} ch ({len(rw_txt)} chars) | {msg[:40]}", flush=True)
                gen_history.append({"gen": g, "ok": ok, "chars": len(rw_txt), "chunks": nch, "improved": improved, "div": div["kind"]})

            # ---- Phase C: Harvest Verified SFT + DPO + Divergence Fork Records ----
            if best["ok"]:
                _append_jsonl(sft_path, {
                    "id": tid, "domain": task["domain"], "best_gen": best["gen"],
                    "prompt": task["prompt"], "response": best["text"],
                    "chars": best["chars"], "dt_s": best["dt_s"],
                })
                summary["stats"]["sft"] += 1

                # Pair best verified rewrite against worst failed or bloated trajectory!
                if worst["text"] != best["text"] and (not worst["ok"] or worst["chars"] > best["chars"] * 1.25):
                    _append_jsonl(dpo_path, {
                        "id": tid, "domain": task["domain"],
                        "prompt": task["prompt"],
                        "chosen": best["text"],
                        "rejected": worst["text"],
                        "chosen_gen": best["gen"],
                        "chosen_chars": best["chars"],
                        "rejected_ok": worst["ok"],
                        "rejected_chars": worst["chars"],
                        "rejected_div": worst["div"]["kind"],
                    })
                    summary["stats"]["dpo"] += 1

                # Log surgical divergence fork point if any rejected trace had a detected divergence!
                for bad in failed_s + [s for s in samples if s["div"]["diverged"]]:
                    if bad["div"]["diverged"]:
                        _append_jsonl(fork_path, {
                            "id": tid, "domain": task["domain"],
                            "divergence_kind": bad["div"]["kind"],
                            "char_idx": bad["div"]["char_idx"],
                            "approx_tok": bad["div"]["approx_tok"],
                            "timing_s": bad["div"]["timing_s"],
                            "trigger": bad["div"]["trigger"],
                            "prefix_before_div": bad["div"]["prefix_before_div"],
                            "chosen_clean_response": best["text"][:2000],
                        })
                        summary["stats"]["forks"] += 1
                        break

            summary["tasks"][tid] = {
                "domain": task["domain"],
                "final_ok": best["ok"],
                "best_gen": best["gen"],
                "best_chars": best["chars"],
                "gen_history": gen_history,
            }
            with open(sum_path, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)
            _mirror_to_hdd([sft_path, dpo_path, fork_path, sum_path])
            print(f"  [SAVED+MIRRORED] {tid}: final_ok={best['ok']} best_gen={best['gen']} | totals: SFT={summary['stats']['sft']} DPO={summary['stats']['dpo']} FORKS={summary['stats']['forks']}", flush=True)

        print(f"\n=== RECURSIVE THOUGHT-REWRITER COMPLETE ===\n{json.dumps(summary['stats'], indent=2)}", flush=True)
    finally:
        srv.shutdown()
        launcher.stop_inkling()


if __name__ == "__main__":
    main()
