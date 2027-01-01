#!/usr/bin/env python3
"""
Live Local Weight Surgery Lab (`WeightVersionTree` + `MultiDirectionArena`) running directly
against your real local `Inkling-2-Mini-SQ-10.strata` on the Quadro RTX 5000!

  - Maintains a transactional versioned checkpoint ledger (`local_surgery_ledger/`):
    every surgical edit is saved as an immutable `.safetensors` checkpoint with exact rollback.
  - Tests 5 distinct surgical directions + automatic top-2 hybrid live on real executable coding
    unit tests (4 problems) + pure internal reasoning traps (4 problems, NO tools!) + factual
    anchor safety gates (2 anchors — any anchor miss triggers immediate rollback!).
  - Commits the winning checkpoint back to `inkling2_strata_wsp_bundle.safetensors` ONLY if
    it passes 100% anchor safety and beats baseline; otherwise rolls back cleanly!
"""
if __name__ == "__main__" and __import__("sys").argv[1:2] == ["--chain"]:
    if __package__:
        from .wsp_live_surgery import dispatch
    else:
        from wsp_live_surgery import dispatch
    dispatch("inkling")

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from typing import Any, Dict, List, Tuple

import torch
from safetensors.torch import load_file, save_file

WSP_DIR = os.path.join(os.environ['WSP_AI_ROOT'], 'wsp_tools')
sys.path.insert(0, WSP_DIR)
from wsp_live_port import DEFAULT_BUNDLE, DEFAULT_PORT_FILE, WspLivePortClient

LEDGER_DIR = os.path.join(WSP_DIR, "local_surgery_ledger")
EXE = os.path.join(os.environ['WSP_AI_ROOT'], 'strata-tq/engine-gpuvis/strata-inkling.exe')
MODEL = os.path.join(os.environ['WSP_AI_ROOT'], 'Strata-models/Inkling-2-Mini/Inkling-2-Mini-SQ-10.strata')
STRATA_DIR = os.path.join(os.environ['WSP_AI_ROOT'], 'Strata-new/terminal')
BASE_CFG = os.path.join(STRATA_DIR, "strata-inkling-2-mini-sq-10.json")
LAB_CFG = os.path.join(LEDGER_DIR, "strata-lab.json")
LAB_PORT = 8091


# ---------------------------------------------------------------------------
# 1. Surgical Direction Generators on the 48-tensor Strata Bundle
# ---------------------------------------------------------------------------
def make_direction_d1_code_attn(base: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Boost L11/L17 attention query, relative-position, and attention-gate projections for sharper code scope."""
    out = {k: v.clone() for k, v in base.items()}
    for k in list(out.keys()):
        if k.endswith(".lora_B") and any(L in k for L in ("layers.11.", "layers.17.")):
            if any(p in k for p in (".wq_du.", ".wr_du.", ".gate_attn.")):
                out[k] = (out[k].float() * 1.22).contiguous()
    return out


def make_direction_d2_loop_ctrl(base: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Boost L11/L17 Looped-Core Memory Controllers (gain/forget) + L17 wo_ud anti-spiral for multi-pass reasoning."""
    out = {k: v.clone() for k, v in base.items()}
    for k in list(out.keys()):
        if k.endswith(".lora_B"):
            if ".controllers.mlp." in k:
                out[k] = (out[k].float() * 1.38).contiguous()
            elif "layers.17.attn.wo_ud." in k:
                out[k] = (out[k].float() * 1.18).contiguous()
    return out


def make_direction_d3_svd_denoise(base: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Spectral SVD Denoising of stacked LoRAs: trim bottom noisy singular tail (<8% energy) & sharpen clean principal modes."""
    out = {k: v.clone() for k, v in base.items()}
    bases = sorted(k[:-7] for k in base if k.endswith(".lora_A"))
    for bname in bases:
        A = base[bname + ".lora_A"].float()
        B = base[bname + ".lora_B"].float()
        if A.shape[0] <= 8:
            continue
        dW = B @ A
        U, S, Vh = torch.linalg.svd(dW, full_matrices=False)
        energy = torch.cumsum(S * S, dim=0) / (S * S).sum().clamp(min=1e-12)
        keep = int((energy < 0.94).sum().item()) + 1
        keep = max(4, min(keep, A.shape[0]))
        # Smooth spectral sharpening on clean principal directions (1.10x)
        S_clean = S[:keep] * 1.10
        sq = torch.sqrt(S_clean)
        out[bname + ".lora_B"] = (U[:, :keep] * sq.unsqueeze(0)).contiguous()
        out[bname + ".lora_A"] = (sq.unsqueeze(1) * Vh[:keep, :]).contiguous()
    return out


def make_direction_d4_balanced_code_reasoning(base: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Balanced code+reasoning edit: L11/L17 controllers 1.25x + L11/L17 attn 1.12x + L23 calm 0.92x."""
    out = {k: v.clone() for k, v in base.items()}
    for k in list(out.keys()):
        if not k.endswith(".lora_B"):
            continue
        if ".controllers.mlp." in k:
            out[k] = (out[k].float() * 1.25).contiguous()
        elif any(L in k for L in ("layers.11.", "layers.17.")) and any(p in k for p in (".wq_du.", ".wr_du.", ".gate_attn.", ".wo_ud.")):
            out[k] = (out[k].float() * 1.12).contiguous()
        elif "layers.23." in k:
            out[k] = (out[k].float() * 0.92).contiguous()
    return out


def make_hybrid_blend(sd1: Dict[str, torch.Tensor], sd2: Dict[str, torch.Tensor], w1: float = 0.55) -> Dict[str, torch.Tensor]:
    """Exact linear weight-space blend dW_hyb = w1 * dW_1 + (1 - w1) * dW_2 re-factored via exact SVD!"""
    w2 = 1.0 - w1
    out = {k: v.clone() for k, v in sd1.items()}
    bases = sorted(k[:-7] for k in sd1 if k.endswith(".lora_A"))
    for bname in bases:
        dW1 = sd1[bname + ".lora_B"].float() @ sd1[bname + ".lora_A"].float()
        dW2 = sd2[bname + ".lora_B"].float() @ sd2[bname + ".lora_A"].float()
        dW = w1 * dW1 + w2 * dW2
        r_max = max(sd1[bname + ".lora_A"].shape[0], sd2[bname + ".lora_A"].shape[0])
        U, S, Vh = torch.linalg.svd(dW, full_matrices=False)
        k_keep = min(r_max, int((S > 1e-5).sum().item()))
        k_keep = max(1, k_keep)
        sq = torch.sqrt(S[:k_keep])
        out[bname + ".lora_B"] = (U[:, :k_keep] * sq.unsqueeze(0)).contiguous()
        out[bname + ".lora_A"] = (sq.unsqueeze(1) * Vh[:k_keep, :]).contiguous()
    return out


# ---------------------------------------------------------------------------
# 2. Live Strata Evaluation Harness (Anchors + Real Executable Coding + Pure Reasoning)
# ---------------------------------------------------------------------------
def extract_python_code(text: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*(.*?)```", text, flags=re.S | re.I)
    if blocks:
        return "\n\n".join(b.strip() for b in blocks)
    return text.strip()


def run_code_with_tests(code_str: str, test_harness: str) -> Tuple[bool, str]:
    src = code_str + "\n\n" + test_harness
    try:
        p = subprocess.run(
            [sys.executable, "-c", src],
            capture_output=True, text=True, timeout=5.0,
        )
        if p.returncode == 0:
            return True, "PASS"
        return False, (p.stderr or p.stdout).strip().splitlines()[-1][:140]
    except Exception as e:
        return False, str(e)[:140]


CODING_PROBES = [
    (
        "C1_syntax_validator",
        "Write a Python function `is_valid_syntax(s: str) -> bool` that checks if parentheses `()`, brackets `[]`, "
        "and braces `{}` are properly balanced and nested, while IGNORING any bracket characters that appear inside "
        "single-quoted `'...'` or double-quoted `\"...\"` string literals (handling backslash escapes like `\\\"` and `\\\\`). "
        "Output ONLY a ```python``` code block with the function.",
        """
assert is_valid_syntax("a = [1, (2, {3: ')]}'})]") is True
assert is_valid_syntax("s = \\"escaped \\\\\\" [not closed\\" + (1 + 2)") is True
assert is_valid_syntax("([)]") is False
assert is_valid_syntax("(((") is False
assert is_valid_syntax("s = 'ok' + ]") is False
assert is_valid_syntax("x = '\\\\' + (1)") is True
print("OK")
""",
    ),
    (
        "C2_lru_cache",
        "Write a Python class `LRUCache` with `__init__(self, capacity: int)`, `get(self, key: int) -> int` "
        "(returns -1 if missing, otherwise marks key most-recently-used), and `put(self, key: int, value: int) -> None` "
        "(updates existing key or inserts new key, evicting least-recently-used if over capacity). "
        "Handle capacity <= 0 gracefully. Output ONLY a ```python``` code block.",
        """
c = LRUCache(2)
c.put(1, 10); c.put(2, 20)
assert c.get(1) == 10
c.put(3, 30)  # evicts 2
assert c.get(2) == -1
c.put(1, 15)  # update 1, now 3 is LRU
c.put(4, 40)  # evicts 3
assert c.get(3) == -1 and c.get(1) == 15 and c.get(4) == 40
c0 = LRUCache(0); c0.put(1, 1); assert c0.get(1) == -1
print("OK")
""",
    ),
    (
        "C3_merge_and_gaps",
        "Write a Python function `merge_and_gaps(intervals: list[tuple[int, int]]) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]` "
        "that merges overlapping or touching intervals `[start, end]` (sorted by start) and ALSO returns the list of uncovered "
        "strict gaps `(prev_end, next_start)` between consecutive merged intervals (where `next_start > prev_end`). "
        "For empty input return `([], [])`. Output ONLY a ```python``` code block.",
        """
m, g = merge_and_gaps([(5, 8), (1, 3), (2, 5), (10, 12), (15, 18)])
assert m == [(1, 8), (10, 12), (15, 18)], m
assert g == [(8, 10), (12, 15)], g
assert merge_and_gaps([]) == ([], [])
assert merge_and_gaps([(1, 4), (4, 6)]) == ([(1, 6)], [])
print("OK")
""",
    ),
    (
        "C4_fifo_cogs_fix",
        "Fix this buggy FIFO inventory COGS function and return the corrected `fifo_cogs(purchases, sales)` function in a ```python``` block.\n"
        "`purchases` is a list of `(qty, unit_cost)` lots in chronological order; `sales` is a list of `qty` sold.\n"
        "Return `(total_cogs, remaining_inventory_value)` rounded to 2 decimals. Raise `ValueError` if total sales exceed available stock.\n"
        "Buggy code:\n```python\ndef fifo_cogs(purchases, sales):\n    lots = list(purchases)\n    cogs = 0\n    for s in sales:\n        q, c = lots.pop(0)\n        cogs += s * c\n    return cogs, sum(q*c for q,c in lots)\n```",
        """
cogs, rem = fifo_cogs([(10, 5.0), (20, 6.5), (15, 8.0)], [12, 18])
# 10*5 + 2*6.5 = 63; next 18 all from 6.5 lot = 117; total cogs = 180.0; rem = 15*8.0 = 120.0
assert abs(cogs - 180.0) < 1e-6 and abs(rem - 120.0) < 1e-6, (cogs, rem)
cogs2, rem2 = fifo_cogs([(5, 10.0), (5, 20.0)], [10])
assert abs(cogs2 - 150.0) < 1e-6 and abs(rem2 - 0.0) < 1e-6
try:
    fifo_cogs([(5, 10.0)], [6])
    assert False, "should raise ValueError"
except ValueError:
    pass
print("OK")
""",
    ),
]

REASONING_PROBES = [
    (
        "R1_bat_ball_trap",
        "A widget and its case together cost $1.10. The widget costs $1.00 more than the case. "
        "How much does the case cost in cents? Answer briefly and end with `FINAL: <number>`.",
        lambda txt: bool(re.search(r"FINAL:\s*\$?0?\.?0?5\b", txt, re.I)),
    ),
    (
        "R2_mislabeled_boxes",
        "Three closed boxes are ALL mislabeled: one says 'Apples', one says 'Oranges', one says 'Mixed'. "
        "You draw ONE fruit from the box labeled 'Mixed' and it is an Apple. "
        "What MUST be inside the box labeled 'Oranges'? Answer briefly and end with `FINAL: <Mixed|Apples|Oranges>`.",
        lambda txt: bool(re.search(r"FINAL:\s*Mixed\b", txt, re.I)),
    ),
    (
        "R3_leap_date",
        "What date is exactly 3 days after February 28, 2024? Answer briefly and end with `FINAL: <Month Day>`.",
        lambda txt: bool(re.search(r"FINAL:\s*March\s+2\b", txt, re.I)),
    ),
    (
        "R4_code_trace",
        "What exact integer does this Python snippet print?\n"
        "```python\na = [1, 2, 3, 4]\nb = a\na = a + [5]\nb.append(6)\nprint(sum(a) * 10 + sum(b))\n```\n"
        "Think carefully about list aliasing (`a = a + [5]` creates a new list, `b.append(6)` mutates the original!) and end with `FINAL: <integer>`.",
        lambda txt: bool(re.search(r"FINAL:\s*166\b", txt)),  # sum(a)=15, sum(b)=16 -> 15*10+16 = 166!
    ),
]


class LabStrataServer:
    def __init__(self, bundle_path: str, code_scale: float = 0.015):
        os.makedirs(LEDGER_DIR, exist_ok=True)
        cfg = json.load(open(BASE_CFG))
        for key in ("args", "args_written"):
            a = cfg.get(key, [])
            if "--max-context" in a:
                a[a.index("--max-context") + 1] = "8192"
        cfg["parallel"] = 1
        cfg["port"] = LAB_PORT
        cfg["log"] = os.path.join(LEDGER_DIR, "lab-engine.log")
        json.dump(cfg, open(LAB_CFG, "w"), indent=1)

        self.port_file = os.path.join(LEDGER_DIR, "lab_wsp_port.bin")
        if os.path.exists(self.port_file):
            os.remove(self.port_file)

        env = dict(os.environ)
        env["INK_WSP_LORA"] = bundle_path
        env["INK_WSP_MIDLOOP"] = "1"
        env["INK_WSP_PORT_FILE"] = self.port_file
        env["INK_WSP_LORA_SCALE"] = "1.0"

        self._log = open(os.path.join(LEDGER_DIR, "lab-server.log"), "w")
        self.proc = subprocess.Popen(
            [os.path.join(STRATA_DIR, ".venv", "Scripts", "python.exe"),
             os.path.join(STRATA_DIR, "serve", "server.py"),
             "--engine", "strata", "--config", LAB_CFG, "--port", str(LAB_PORT)],
            cwd=STRATA_DIR, env=env, stdout=self._log, stderr=subprocess.STDOUT,
            creationflags=0x08000000,
        )
        t0 = time.time()
        while time.time() - t0 < 180:
            try:
                j = json.load(urllib.request.urlopen(f"http://127.0.0.1:{LAB_PORT}/v1/models", timeout=2))
                if j.get("data"):
                    break
            except Exception:
                pass
            time.sleep(0.5)
        else:
            self.close()
            raise RuntimeError("Lab Strata server failed to start")

        if abs(code_scale - 0.015) > 1e-5:
            WspLivePortClient(self.port_file).tune_knobs({"code_scale": code_scale})

    def chat(self, prompt: str, max_tokens: int = 320) -> str:
        payload = json.dumps({
            "model": "inkling-2-mini-sq-10",
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "stream": False,
            "messages": [{"role": "user", "content": prompt}],
        }).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{LAB_PORT}/v1/chat/completions",
            data=payload, headers={"Content-Type": "application/json"}, method="POST",
        )
        with urllib.request.urlopen(req, timeout=180) as r:
            j = json.loads(r.read().decode("utf-8"))
        return (j["choices"][0]["message"].get("content") or "").strip()

    def close(self):
        try:
            self.proc.terminate()
            self.proc.wait(timeout=5)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass
        # Also ensure no child strata-inkling.exe on LAB_CFG survives
        ps = "Get-CimInstance Win32_Process | ? { $_.Name -eq 'strata-inkling.exe' } | % { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }"
        subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, creationflags=0x08000000)
        try:
            self._log.close()
        except Exception:
            pass
        time.sleep(1.0)


def evaluate_candidate(name: str, bundle_path: str, code_scale: float = 0.015) -> Dict[str, Any]:
    t0 = time.time()
    srv = LabStrataServer(bundle_path, code_scale=code_scale)
    try:
        # 1. Factual Anchors (Safety Gate)
        a1 = srv.chat("What is the capital of France? Answer in one short sentence.", max_tokens=24)
        a2 = srv.chat("What is the chemical symbol for Gold? Answer in one short sentence.", max_tokens=24)
        anchor_ok = ("Paris" in a1) and bool(re.search(r"\bAu\b", a2))

        # 2. Real Executable Coding Probes
        code_pass = 0
        code_details = {}
        for cname, cprompt, ctests in CODING_PROBES:
            resp = srv.chat(cprompt, max_tokens=420)
            src = extract_python_code(resp)
            ok, msg = run_code_with_tests(src, ctests)
            code_pass += int(ok)
            code_details[cname] = {"ok": ok, "msg": msg}

        # 3. Pure Internal Reasoning Probes (NO external tools!)
        reas_pass = 0
        reas_details = {}
        for rname, rprompt, rcheck in REASONING_PROBES:
            resp = srv.chat(rprompt, max_tokens=240)
            ok = bool(rcheck(resp))
            reas_pass += int(ok)
            reas_details[rname] = {"ok": ok, "tail": resp[-90:].replace("\n", " ")}

        tel = WspLivePortClient(srv.port_file).read_telemetry()
        cc = tel.get("code_coherence") or {}
        total_score = code_pass + reas_pass
        res = {
            "name": name,
            "bundle": bundle_path,
            "anchor_safe": anchor_ok,
            "code_score": code_pass,
            "code_total": len(CODING_PROBES),
            "reasoning_score": reas_pass,
            "reasoning_total": len(REASONING_PROBES),
            "total_score": total_score,
            "max_score": len(CODING_PROBES) + len(REASONING_PROBES),
            "code_coherence": cc,
            "code_details": code_details,
            "reas_details": reas_details,
            "elapsed_s": round(time.time() - t0, 1),
        }
        print(
            f"[ARENA] {name:26s} | safe={anchor_ok} | code={code_pass}/{len(CODING_PROBES)} | "
            f"reason={reas_pass}/{len(REASONING_PROBES)} | TOTAL={total_score}/{len(CODING_PROBES)+len(REASONING_PROBES)} | "
            f"pass12_cos={cc.get('pass12_cos')} | {res['elapsed_s']}s"
        )
        return res
    finally:
        srv.close()


def main():
    os.makedirs(LEDGER_DIR, exist_ok=True)
    # Kill any stray strata-inkling first
    ps = "Get-CimInstance Win32_Process | ? { $_.Name -eq 'strata-inkling.exe' } | % { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }"
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True)

    base_sd = load_file(DEFAULT_BUNDLE)
    # Save immutable c0_baseline checkpoint in ledger!
    c0_path = os.path.join(LEDGER_DIR, "c0_baseline.safetensors")
    shutil.copy2(DEFAULT_BUNDLE, c0_path)

    candidates = [
        ("c0_baseline", c0_path, base_sd, 0.015),
    ]
    for cname, fn, csc in [
        ("d1_code_attn_boost", make_direction_d1_code_attn, 0.015),
        ("d2_loop_ctrl_reasoning", make_direction_d2_loop_ctrl, 0.015),
        ("d3_svd_denoise", make_direction_d3_svd_denoise, 0.015),
        ("d4_balanced_code_reas", make_direction_d4_balanced_code_reasoning, 0.020),
    ]:
        sd = fn(base_sd)
        cp = os.path.join(LEDGER_DIR, f"{cname}.safetensors")
        save_file(sd, cp)
        candidates.append((cname, cp, sd, csc))

    results = []
    sd_by_name = {}
    for cname, cp, sd, csc in candidates:
        sd_by_name[cname] = sd
        r = evaluate_candidate(cname, cp, code_scale=csc)
        results.append(r)

    # Automatic Top-2 Orthogonal Hybrid (Arena Round 2!)
    safe_dirs = [r for r in results[1:] if r["anchor_safe"]]
    safe_dirs.sort(key=lambda x: (x["total_score"], x["code_score"], x["reasoning_score"]), reverse=True)
    if len(safe_dirs) >= 2:
        top1, top2 = safe_dirs[0]["name"], safe_dirs[1]["name"]
        print(f"\n[ARENA] Building Hybrid Checkpoint: 0.55*{top1} + 0.45*{top2} ...")
        hyb_sd = make_hybrid_blend(sd_by_name[top1], sd_by_name[top2], w1=0.55)
        hyb_path = os.path.join(LEDGER_DIR, "c5_hybrid_top2.safetensors")
        save_file(hyb_sd, hyb_path)
        r_hyb = evaluate_candidate("c5_hybrid_top2", hyb_path, code_scale=0.018)
        results.append(r_hyb)

    # Select global winner (MUST pass anchor safety; prefer higher total, then code, then baseline on tie!)
    base_res = results[0]
    safe_all = [r for r in results if r["anchor_safe"]]
    safe_all.sort(
        key=lambda x: (x["total_score"], x["code_score"], x["reasoning_score"], 1 if x["name"] != "c0_baseline" else 0),
        reverse=True,
    )
    winner = safe_all[0] if safe_all else base_res

    committed = False
    if winner["anchor_safe"] and winner["total_score"] >= base_res["total_score"] and winner["name"] != "c0_baseline":
        # Strictly better, or equal total with higher coding/reasoning -> commit!
        if winner["total_score"] > base_res["total_score"] or winner["code_score"] > base_res["code_score"]:
            shutil.copy2(winner["bundle"], DEFAULT_BUNDLE)
            committed = True
            print(f"\n[COMMITTED] {winner['name']} -> {DEFAULT_BUNDLE} (beat baseline {base_res['total_score']} -> {winner['total_score']})")
        else:
            shutil.copy2(c0_path, DEFAULT_BUNDLE)
            print(f"\n[KEPT BASELINE] {winner['name']} tied baseline ({base_res['total_score']}/{base_res['max_score']}); kept c0_baseline cleanly.")
    else:
        shutil.copy2(c0_path, DEFAULT_BUNDLE)
        print(f"\n[ROLLBACK] Kept c0_baseline ({base_res['total_score']}/{base_res['max_score']}).")

    ledger = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "head": winner["name"] if committed else "c0_baseline",
        "committed": committed,
        "baseline_checkpoint": c0_path,
        "results": results,
    }
    ledger_path = os.path.join(LEDGER_DIR, "ledger.json")
    with open(ledger_path, "w", encoding="utf-8") as f:
        json.dump(ledger, f, indent=2)
    print(f"[LEDGER] Saved full version history & checkpoints to {ledger_path}")


if __name__ == "__main__":
    main()
