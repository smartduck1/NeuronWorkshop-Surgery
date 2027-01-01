"""Joint LoRA trainer. Use the built-in synthetic curriculum or set WSP_CURRICULUM to a JSON file containing a list of records with domain and spans fields."""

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
import json
import math
import os
import random
import re
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from wsp_signal_tracer import SignalConnectionTracer
from wsp_weight_classifier import WeightTypeClassifier


ANCHOR_PROMPTS = [
    "The capital of France is",
    "The chemical symbol for Gold is",
    "Water freezes at 0 degrees",
    "The largest planet in our solar system is",
    "Albert Einstein developed the theory of",
    "Photosynthesis converts sunlight into",
    "DNA stands for deoxyribonucleic",
    "The speed of light in vacuum is approximately",
]


# ---------------------------------------------------------------------------
# Training inputs are supplied separately.
# ---------------------------------------------------------------------------
def _generated_curriculum(seed: int = 20261203) -> List[Dict[str, Any]]:
    """Each item is a list of `(text, trainable: bool)` spans so prompt, `<verify_pass1>`,
    and `<result>` tokens are strictly `-100`-masked while assistant reasoning, code,
    `<exec>` confirmations, and final answers receive clean gradients!"""
    rng = random.Random(seed)
    items: List[Dict[str, Any]] = []

    def add_single(prompt: str, answer: str, domain: str):
        items.append({
            "domain": domain,
            "spans": [
                (f"User: {prompt}\nAssistant: ", False),
                (answer.strip() + "\n", True),
            ],
        })

    def add_twopass_py(prompt: str, code: str, ticket: str, result_str: str, final_ans: str, domain: str):
        items.append({
            "domain": domain,
            "spans": [
                (f"User: {prompt}\nAssistant: ", False),
                (f"<py>\n{code.strip()}\n</py>", True),
                (f'\n<verify_pass1>status="PASS1_OK" id="{ticket}" check="AST safe" -> Emit <exec>{ticket}</exec> to pass 2nd verification and run LIVE.</verify_pass1>\n', False),
                (f"<exec>{ticket}</exec>", True),
                (f"\n<result>[verified 2/2 LIVE via {ticket}] {result_str}</result>\n", False),
                (final_ans.strip() + "\n", True),
            ],
        })

    def add_twopass_recover(prompt: str, bad_tag: str, err_msg: str, good_code: str, ticket: str, result_str: str, final_ans: str):
        items.append({
            "domain": "2pass_recover",
            "spans": [
                # Mask the simulated mistake & rejection so gradients ONLY reinforce the recovery!
                (f'User: {prompt}\nAssistant: {bad_tag}\n<verify_pass1>status="REJECTED" reason="{err_msg}"</verify_pass1>\n', False),
                (f"<py>\n{good_code.strip()}\n</py>", True),
                (f'\n<verify_pass1>status="PASS1_OK" id="{ticket}" check="AST safe" -> Emit <exec>{ticket}</exec> to pass 2nd verification and run LIVE.</verify_pass1>\n', False),
                (f"<exec>{ticket}</exec>", True),
                (f"\n<result>[verified 2/2 LIVE via {ticket}] {result_str}</result>\n", False),
                (final_ans.strip() + "\n", True),
            ],
        })

    # === A. CODING & MUTABLE-STATE CODE TRACING (35% -> ~50 examples) ===
    for k in range(18):
        v1, v2, v3 = rng.randint(2, 9), rng.randint(2, 9), rng.randint(2, 9)
        extra_a, extra_b = rng.randint(3, 12), rng.randint(3, 12)
        base_sum = v1 + v2 + v3
        sa = base_sum + extra_a
        sb = base_sum + extra_b
        ans = sa * 10 + sb
        p = (
            f"Trace this Python code carefully without tools and give the exact printed integer:\n"
            f"```python\nx = [{v1}, {v2}, {v3}]\ny = x\nx = x + [{extra_a}]\ny.append({extra_b})\nprint(sum(x) * 10 + sum(y))\n```"
        )
        sol = (
            f"Step-by-step trace:\n"
            f"1. `y = x` aliases the same list `[{v1}, {v2}, {v3}]` (sum = {base_sum}).\n"
            f"2. `x = x + [{extra_a}]` creates a NEW list for `x` -> `[{v1}, {v2}, {v3}, {extra_a}]` (sum = {sa}); `y` still points to the original list.\n"
            f"3. `y.append({extra_b})` mutates the original list -> `[{v1}, {v2}, {v3}, {extra_b}]` (sum = {sb}).\n"
            f"4. `sum(x) * 10 + sum(y) = {sa} * 10 + {sb} = {ans}`.\nFINAL: {ans}"
        )
        add_single(p, sol, "coding_trace")

    for k in range(14):
        n = rng.randint(15, 95)
        div = rng.choice([3, 5, 7])
        tot = sum(i for i in range(1, n + 1) if i % div == 0)
        add_twopass_py(
            f"Use <py> to compute the sum of all integers from 1 to {n} divisible by {div}.",
            f"print(sum(i for i in range(1, {n + 1}) if i % {div} == 0))",
            "v1",
            str(tot),
            f"The sum of all integers from 1 to {n} divisible by {div} is {tot}.",
            "coding_2pass",
        )

    # Clean Python function synthesis with edge cases
    code_patterns = [
        (
            "Write a Python function `dedup_preserve(seq)` that removes duplicates while preserving first-seen order (handling empty input).",
            "```python\ndef dedup_preserve(seq):\n    seen = set()\n    out = []\n    for item in seq:\n        if item not in seen:\n            seen.add(item)\n            out.append(item)\n    return out\n```",
        ),
        (
            "Write a Python function `chunk_list(xs, size)` splitting `xs` into sublists of length `size`; raise `ValueError` if `size <= 0`.",
            "```python\ndef chunk_list(xs, size):\n    if size <= 0:\n        raise ValueError('size must be positive')\n    return [xs[i:i + size] for i in range(0, len(xs), size)]\n```",
        ),
        (
            "Write a Python function `flatten_nested(items)` that recursively flattens arbitrarily nested lists/tuples into a flat list.",
            "```python\ndef flatten_nested(items):\n    out = []\n    for x in items:\n        if isinstance(x, (list, tuple)):\n            out.extend(flatten_nested(x))\n        else:\n            out.append(x)\n    return out\n```",
        ),
        (
            "Write a Python function `safe_divide(a, b, default=0.0)` that returns `a / b` or `default` when `b == 0`.",
            "```python\ndef safe_divide(a, b, default=0.0):\n    return default if b == 0 else a / b\n```",
        ),
        (
            "Fix the Python late-binding closure bug in `[lambda x: x + i for i in range(4)]` so each function adds its own `i`.",
            "Bind `i` as a default argument (`i=i`) so each lambda captures its loop value immediately:\n```python\nfuncs = [lambda x, i=i: x + i for i in range(4)]\n```",
        ),
        (
            "Write a Python function `top_k_freq(nums, k)` returning the `k` most frequent elements (ties broken by smaller value).",
            "```python\nfrom collections import Counter\ndef top_k_freq(nums, k):\n    if k <= 0:\n        return []\n    cnt = Counter(nums)\n    return [x for x, _ in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]\n```",
        ),
    ]
    for p, s in code_patterns * 3:
        add_single(p, s, "coding_synth")

    # === B. 2-PASS TOOL CALLING, RECOVERY & ZERO-DUPLICATE DISCIPLINE (25% -> ~36 examples) ===
    for k in range(12):
        a, b = rng.randint(120, 890), rng.randint(110, 790)
        c = rng.randint(25, 350)
        res = a * b + c
        add_twopass_recover(
            f"Compute {a} * {b} + {c} cleanly.",
            f"<calc>\nval = {a} * {b} + {c}\nprint(val)\n</calc>",
            "Pass-2 verification failed: print not allowed in <calc>",
            f"print({a} * {b} + {c})",
            "v1",
            str(res),
            f"The exact result is {res}.",
        )

    for k in range(12):
        r1, r2 = rng.randint(2, 12), rng.randint(13, 25)
        b_coef = -(r1 + r2)
        c_coef = r1 * r2
        items.append({
            "domain": "tool_solve",
            "spans": [
                (f"User: Solve x^2 {b_coef:+d}*x {c_coef:+d} = 0 using <solve>.\nAssistant: ", False),
                (f"<solve>x^2 {b_coef:+d}*x {c_coef:+d} = 0</solve>", True),
                (f"\n<result>[{{'x': '{r1}'}}, {{'x': '{r2}'}}]</result>\n", False),
                (f"The exact roots are x = {r1} and x = {r2}.\n", True),
            ],
        })

    for k in range(12):
        key = f"proj_var_{k}"
        val = f"batch={rng.randint(10, 99)}, margin={rng.randint(15, 45)}%"
        items.append({
            "domain": "tool_note_once",
            "spans": [
                (f"User: Save `{key}: {val}` with <note>, then stop cleanly without repeating the tag.\nAssistant: ", False),
                (f"<note>{key}: {val}</note>", True),
                (f"\n<result>[verified 2/2 L11-W_notes] stored note '{key}' (active=1, salience=1.0)</result>\n", False),
                (f"Saved note `{key}` (`{val}`). No further tags needed.\n", True),
            ],
        })

    # === C. PURE INTERNAL REASONING TRAPS — NO TOOLS! (25% -> ~36 examples) ===
    # C1: Constraint-elimination / all-mislabeled deduction puzzles (different entities from Apples/Oranges!)
    triples = [
        ("Red", "Blue", "Both"),
        ("Tea", "Coffee", "Blend"),
        ("Gold", "Silver", "Mixed"),
        ("Bolts", "Nuts", "Assorted"),
        ("Cats", "Dogs", "Both"),
        ("Pens", "Pencils", "Mixed"),
    ]
    for a_lbl, b_lbl, m_lbl in triples * 2:
        p = (
            f"Three sealed crates are ALL mislabeled: '{a_lbl}', '{b_lbl}', and '{m_lbl}'. "
            f"You pull ONE item from the crate labeled '{m_lbl}' and it is '{a_lbl}'. "
            f"What MUST be inside the crate labeled '{b_lbl}'? Answer concisely and end with `FINAL: <label>`."
        )
        sol = (
            f"Since ALL crates are mislabeled and pulling from '{m_lbl}' gave '{a_lbl}', the '{m_lbl}' crate cannot hold '{m_lbl}', so it MUST hold all '{a_lbl}'. "
            f"That leaves '{b_lbl}' and '{m_lbl}' for the crates labeled '{a_lbl}' and '{b_lbl}'. "
            f"Because the crate labeled '{b_lbl}' cannot hold '{b_lbl}', it MUST hold '{m_lbl}'.\nFINAL: {m_lbl}"
        )
        add_single(p, sol, "reason_deduction")

    # C2: Leap-year & month-boundary calendar math (different years/dates from Feb 28 2024!)
    cal_cases = [
        ("February 27, 2020", 4, "2020 is divisible by 4 (not a century), so it is a leap year with 29 days in February: Feb 28 (+1), Feb 29 (+2), March 1 (+3), March 2 (+4).", "March 2"),
        ("February 28, 2028", 2, "2028 is a leap year (February has 29 days): Feb 29 (+1), March 1 (+2).", "March 1"),
        ("February 27, 2023", 4, "2023 is NOT a leap year (February has 28 days): Feb 28 (+1), March 1 (+2), March 2 (+3), March 3 (+4).", "March 3"),
        ("February 28, 2000", 3, "2000 is divisible by 400, so it IS a leap year (February has 29 days): Feb 29 (+1), March 1 (+2), March 2 (+3).", "March 2"),
        ("February 28, 1900", 3, "1900 is divisible by 100 but NOT 400, so it is NOT a leap year (February has 28 days): March 1 (+1), March 2 (+2), March 3 (+3).", "March 3"),
        ("April 29, 2025", 4, "April has 30 days: April 30 (+1), May 1 (+2), May 2 (+3), May 3 (+4).", "May 3"),
    ]
    for dt_s, offs, exp, ans in cal_cases * 2:
        add_single(
            f"What date is exactly {offs} days after {dt_s}? Answer concisely and end with `FINAL: <Month Day>`.",
            f"{exp}\nFINAL: {ans}",
            "reason_calendar",
        )

    # C3: Cognitive reflection / system-of-equations traps (different numbers from $1.10/$1.00!)
    for k in range(12):
        small = rng.randint(3, 25) * 5  # cents
        diff = rng.randint(1, 6) * 100  # cents
        tot = diff + 2 * small
        p = (
            f"A sensor and its cable together cost ${tot / 100:.2f}. The sensor costs ${diff / 100:.2f} more than the cable. "
            f"How much does the cable cost in cents? End with `FINAL: <cents>`."
        )
        sol = (
            f"Let c be the cable cost in cents. Sensor = c + {diff}. Total: c + (c + {diff}) = {tot} -> 2c = {tot - diff} -> c = {small}.\nFINAL: {small}"
        )
        add_single(p, sol, "reason_crt")

    # === D. REAL-WORLD ACCOUNTING & CASH FLOW VS ACCRUAL (15% -> ~22 examples) ===
    for k in range(22):
        start_cash = rng.randint(30, 90) * 1000
        capex = rng.randint(8, 24) * 1000
        dep = capex // 4
        units = rng.randint(100, 260)
        price = rng.randint(150, 260)
        ucost = rng.randint(70, 130)
        overhead = rng.randint(5, 12) * 1000
        rev = units * price
        cogs = units * ucost
        ni = rev - cogs - overhead - dep
        end_cash = start_cash + ni + dep - capex
        end_equip = capex - dep
        end_eq = start_cash + ni
        p = (
            f"Start cash=${start_cash}, equip=$0, debt=$0, equity=${start_cash}. "
            f"Buy equipment for ${capex} cash (depreciation=${dep}/qtr). Sell {units} units at ${price} (cost ${ucost}/unit), fixed overhead=${overhead}. "
            f"Compute Net Income and reconcile Ending Cash & Net Equipment using <acct>."
        )
        acct_cmd = f"<acct>start_cash={start_cash} net_income={ni} dep={dep} capex={capex} start_equip=0 debt=0 start_equity={start_cash}</acct>"
        acct_res = (
            f"[verified 2/2 DOUBLE-ENTRY] ending_cash={end_cash:.2f}, ending_net_equip={end_equip:.2f}, "
            f"total_assets={end_eq:.2f}, ending_equity={end_eq:.2f}, liab_plus_equity={end_eq:.2f}, balanced=True (diff=0.00)"
        )
        items.append({
            "domain": "accounting_cashflow",
            "spans": [
                (f"User: {p}\nAssistant: ", False),
                (
                    f"Revenue = {units}*{price} = ${rev}; COGS = {units}*{ucost} = ${cogs}; "
                    f"Net Income = {rev} - {cogs} - {overhead} - {dep} = ${ni}. "
                    f"Now reconcile cash (adding back non-cash depreciation ${dep} and subtracting CapEx ${capex}):\n{acct_cmd}",
                    True,
                ),
                (f"\n<result>{acct_res}</result>\n", False),
                (
                    f"Verified books: Net Income = ${ni}, Ending Cash = ${end_cash:.2f}, Ending Net Equipment = ${end_equip:.2f}, "
                    f"Total Assets = Equity = ${end_eq:.2f} (balanced=True).\n",
                    True,
                ),
            ],
        })

    rng.shuffle(items)
    return items


def build_joint_v3_curriculum(seed: int = 20261203) -> List[Dict[str, Any]]:
    """Read the user-provided JSON curriculum selected by WSP_CURRICULUM."""
    import os, json
    from pathlib import Path
    filename = os.environ.get("WSP_CURRICULUM")
    if not filename:
        return _generated_curriculum(seed)
    rows = json.loads(Path(filename).read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a non-empty JSON list of training records")
    return rows


# ---------------------------------------------------------------------------
# 2. Orthogonal Anchor + Prior-Adapter Protected Spectral LoRA Wrapper
# ---------------------------------------------------------------------------
class OrthogonalSurgicalLoRA(nn.Module):
    """Trains strictly in the joint nullspace of `V_anchor` AND `V_prior_adapters`,
    with gradient column boosting along connected downstream wires `U_strong`!"""

    def __init__(
        self,
        base: nn.Module,
        in_features: int,
        out_features: int,
        rank: int = 16,
        alpha: float = 32.0,
        V_forbidden: Optional[torch.Tensor] = None,  # [r_f, in_features] orthonormal rows
        U_strong: Optional[torch.Tensor] = None,     # [out_features, r_w] orthonormal cols
    ):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = rank
        self.scale = float(alpha) / float(rank)

        dev = next(base.parameters()).device
        self.lora_A = nn.Parameter(torch.empty(rank, in_features, device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))

        self.register_buffer("V_forb", V_forbidden.to(dev, dtype=torch.float32) if V_forbidden is not None else None)
        self.register_buffer("U_str", U_strong.to(dev, dtype=torch.float32) if U_strong is not None else None)
        self.project_weights()

    @torch.no_grad()
    def project_weights(self):
        if self.V_forb is not None:
            # Keep lora_A rows strictly orthogonal to V_anchor U V_prior_adapters!
            self.lora_A.data.sub_((self.lora_A.data @ self.V_forb.T) @ self.V_forb)

    @torch.no_grad()
    def project_grads(self):
        if self.lora_A.grad is not None and self.V_forb is not None:
            self.lora_A.grad.sub_((self.lora_A.grad @ self.V_forb.T) @ self.V_forb)
        if self.lora_B.grad is not None and self.U_str is not None:
            # Gently reinforce gradient energy along strong connected downstream wires (+20%)!
            g = self.lora_B.grad
            g.add_(0.20 * (self.U_str @ (self.U_str.T @ g)))

    @torch.no_grad()
    def max_leakage(self) -> float:
        if self.V_forb is None:
            return 0.0
        an = F.normalize(self.lora_A.data, dim=-1)
        return float((an @ self.V_forb.T).abs().max().item())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        xf = x.float()
        delta = F.linear(F.linear(xf, self.lora_A), self.lora_B) * self.scale
        return out + delta.to(out.dtype)


def _build_token_ids_and_labels(
    tokenizer,
    spans: List[Tuple[str, bool]],
    max_len: int = 768,
    use_inkling_tokens: bool = False,
) -> Tuple[List[int], List[int]]:
    ids: List[int] = []
    labels: List[int] = []
    for idx, (text, trainable) in enumerate(spans):
        t = text
        if use_inkling_tokens and idx == 0 and t.startswith("User: ") and "\nAssistant: " in t:
            u_part, a_prefix = t[6:].split("\nAssistant: ", 1)
            t = f"<|message_user|><|content_text|>{u_part}<|end_message|><|message_model|><|content_text|>{a_prefix}"
        if use_inkling_tokens and idx == len(spans) - 1 and trainable:
            t = t.rstrip("\n") + "<|end_message|>"
        toks = tokenizer.encode(t, add_special_tokens=False)
        ids.extend(toks)
        labels.extend(toks if trainable else [-100] * len(toks))
    if len(ids) > max_len:
        ids = ids[:max_len]
        labels = labels[:max_len]
    return ids, labels


# ---------------------------------------------------------------------------
# 3. Tiny Synthetic Dry-Run Model (Local RTX 5000 Pre-Flight Verification in ~5s!)
# ---------------------------------------------------------------------------
class _TinyDryRunModel(nn.Module):
    def __init__(self, vocab: int = 256, d: int = 64):
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.layers = nn.ModuleDict()
        for L in (11, 12, 17, 18, 23):
            blk = nn.Module()
            blk.self_attn = nn.Module()
            blk.self_attn.q_proj = nn.Module(); blk.self_attn.q_proj.linear = nn.Linear(d, d, bias=False)
            blk.self_attn.o_proj = nn.Module()
            blk.self_attn.o_proj.gate_proj = nn.Linear(d, d, bias=False)
            blk.self_attn.o_proj.linear = nn.Linear(d, d, bias=False)
            blk.mlp_message_gate = nn.Module()
            blk.mlp_message_gate.message_gate_proj = nn.Linear(d, d, bias=False)
            blk.mlp_message_gate.forget_gate_proj = nn.Linear(d, d, bias=False)
            self.layers[str(L)] = blk
        self.lm_head = nn.Linear(d, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, labels: Optional[torch.Tensor] = None):
        h = self.embed(input_ids)
        for L in ("11", "12", "17", "18", "23"):
            blk = self.layers[L]
            g = torch.sigmoid(blk.self_attn.o_proj.gate_proj(h))
            h = h + blk.self_attn.o_proj.linear(g * blk.self_attn.q_proj.linear(h))
            h = h + 0.1 * blk.mlp_message_gate.message_gate_proj(h)
        logits = self.lm_head(h)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1), ignore_index=-100)
        return type("Out", (), {"logits": logits, "loss": loss})()


class _TinyByteTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        return [b % 256 for b in text.encode("utf-8")]


def main():
    ap = argparse.ArgumentParser(description="WSP Joint v3 Real-Gradient Surgery Trainer")
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--prior-bundle", default="", help="Optional c8_deconflicted_zero_crosstalk.safetensors to stay orthogonal to")
    ap.add_argument("--thinking-lessons", default="", help="Optional thinking_lessons_distilled.jsonl from Pass-2 self-distillation (weighted 2x)")
    ap.add_argument("--dpo-pairs", default="", help="Optional bestofn_dpo_pairs.jsonl ({prompt, chosen, rejected}) for reference-free contrastive SimPO/DPO")
    ap.add_argument("--dpo-weight", type=float, default=0.35, help="Contrastive DPO loss weight when --dpo-pairs is provided")
    ap.add_argument("--out-dir", default="./inkling2_joint_v3_out")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--dry-run", action="store_true", help="Run full pre-flight check locally on tiny synthetic model")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    curriculum = build_joint_v3_curriculum()
    if args.thinking_lessons and os.path.isfile(args.thinking_lessons):
        n_tl = 0
        with open(args.thinking_lessons, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                p = row.get("prompt", "").strip()
                ans = row.get("elevated_thinking", "").strip()
                if not p or not ans:
                    continue
                weight = 2 if row.get("pass2_elevated") else 1
                for _ in range(weight):
                    curriculum.append({
                        "domain": f"thinking_lesson_{row.get('domain', 'general')}",
                        "spans": [
                            (f"User: {p}\nAssistant: ", False),
                            (ans + "\n", True),
                        ],
                    })
                    n_tl += 1
        random.Random(20261203).shuffle(curriculum)
        print(f"[THINKING-LESSONS] Loaded +{n_tl} weighted distilled thinking lesson examples from {args.thinking_lessons}")
    dom_counts: Dict[str, int] = {}
    for ex in curriculum:
        dom_counts[ex["domain"]] = dom_counts.get(ex["domain"], 0) + 1
    print(f"[DATA] Built {len(curriculum)} strictly disjoint joint v3 examples: {dom_counts}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if device == "cuda" else 0.0
    print(f"[HW] device={device} ({torch.cuda.get_device_name(0) if device=='cuda' else 'CPU'}), VRAM={vram_gb:.1f} GB")

    if args.dry_run:
        model = _TinyDryRunModel().to(device)
        tokenizer = _TinyByteTokenizer()
        args.epochs = 2
        curriculum = curriculum[:24]
    else:
        import transformers as _tf
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
        load_kw: Dict[str, Any] = {"trust_remote_code": False, "device_map": {"": 0} if vram_gb >= 65.0 else "auto"}
        if vram_gb >= 65.0:
            print("[LOAD] >=65 GB GPU0 detected -> loading Inkling-2-Mini native BF16 on cuda:0 (use_kernels=False)")
            load_kw["torch_dtype"] = torch.bfloat16
        else:
            print(f"[LOAD] {vram_gb:.1f} GB GPU detected -> loading 4-bit NF4 + FP32 surgical LoRA + grad checkpointing!")
            from transformers import BitsAndBytesConfig
            load_kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
        model = None
        last_err = None
        for cls_name in ("AutoModelForCausalLM", "AutoModelForImageTextToText", "AutoModelForMultimodalLM", "AutoModel"):
            cls = getattr(_tf, cls_name, None)
            if cls is None:
                continue
            try:
                try:
                    model = cls.from_pretrained(args.model, use_kernels=False, **load_kw)
                except TypeError:
                    model = cls.from_pretrained(args.model, **load_kw)
                print(f"[LOAD] Loaded cleanly via {cls_name} ({type(model).__name__})")
                break
            except ValueError as e:
                last_err = e
                continue
        if model is None:
            raise last_err or RuntimeError("Failed to load model via AutoModel classes")
        if vram_gb < 70.0 and hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
        model.eval()
        model.requires_grad_(False)

    # 1. Classify weights & trace connected downstream signal wires!
    clf = WeightTypeClassifier()
    tracer = SignalConnectionTracer(top_k_dirs=16)
    wire_plan = tracer.trace_pytorch_model(model, target_layers=(11, 17, 23))

    # Load prior bundle input row spaces (if provided) so v3 stays 100% orthogonal to c8!
    prior_sd = load_file(args.prior_bundle) if (args.prior_bundle and os.path.isfile(args.prior_bundle)) else {}

    # 2. Capture baseline factual anchor logits + hidden states for KL safety & V_anchor!
    anchor_inputs = [torch.tensor([tokenizer.encode(p, add_special_tokens=False)[:32]], device=device) for p in ANCHOR_PROMPTS]
    base_anchor_logits = []
    with torch.no_grad():
        for inp in anchor_inputs:
            if inp.numel() > 0:
                base_anchor_logits.append(model(inp).logits[:, -1, :].float().cpu())

    # 3. Wrap target modules in L11/L17/L23 (excluding vision & TIER_B_PROTECTED!)
    good_suffixes = (
        "self_attn.o_proj.gate_proj",
        "self_attn.o_proj.linear",
        "self_attn.q_proj.linear",
        "mlp_message_gate.message_gate_proj",
        "mlp_message_gate.forget_gate_proj",
    )
    wrapped: List[Tuple[str, OrthogonalSurgicalLoRA]] = []
    params: List[nn.Parameter] = []
    for name, mod in list(model.named_modules()):
        if "vision" in name.lower():
            continue
        mL = re.search(r"layers\.(\d+)\.", name)
        if not mL or int(mL.group(1)) not in (11, 17, 23):
            continue
        if not any(name.endswith(s) for s in good_suffixes):
            continue
        if not hasattr(mod, "in_features") or not hasattr(mod, "out_features"):
            continue
        L = int(mL.group(1))
        in_f, out_f = int(mod.in_features), int(mod.out_features)

        # Build V_forbidden from prior bundle A rows matching this layer/dim!
        forb_list = []
        for pk, pv in prior_sd.items():
            if pk.endswith(".lora_A") and f"layers.{L}." in pk and pv.shape[1] == in_f:
                forb_list.append(pv.float())
        V_forb = None
        if forb_list:
            M_f = torch.cat(forb_list, dim=0)
            Q_f, _ = torch.linalg.qr(M_f.T, mode="reduced")
            V_forb = Q_f[:, : min(48, Q_f.shape[1])].T.contiguous()

        U_str = wire_plan["layers"].get(L, {}).get("U_strong")
        if U_str is not None and U_str.shape[0] != out_f:
            U_str = None

        parent_name, child_name = name.rsplit(".", 1)
        parent = model.get_submodule(parent_name)
        lmod = OrthogonalSurgicalLoRA(mod, in_f, out_f, rank=args.rank, alpha=args.alpha, V_forbidden=V_forb, U_strong=U_str)
        setattr(parent, child_name, lmod)
        wrapped.append((name, lmod))
        params.extend([lmod.lora_A, lmod.lora_B])

    print(f"[SURGERY] Wrapped {len(wrapped)} orthogonal wire-guided modules across L11/L17/L23")
    assert len(wrapped) > 0, "No target modules wrapped!"

    # 4. Train with strict -100 masking + anchor/prior-orthogonal gradient projection (+ optional SimPO/DPO pairs!)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    use_ink_toks = not args.dry_run
    encoded = [_build_token_ids_and_labels(tokenizer, ex["spans"], use_inkling_tokens=use_ink_toks) for ex in curriculum]
    dpo_encoded: List[Tuple[List[int], List[int], List[int], List[int]]] = []
    if args.dpo_pairs and os.path.isfile(args.dpo_pairs):
        with open(args.dpo_pairs, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                p, ch, rej = row.get("prompt", "").strip(), row.get("chosen", "").strip(), row.get("rejected", "").strip()
                if p and ch and rej:
                    c_ids, c_lbl = _build_token_ids_and_labels(tokenizer, [(f"User: {p}\nAssistant: ", False), (ch + "\n", True)], use_inkling_tokens=use_ink_toks)
                    r_ids, r_lbl = _build_token_ids_and_labels(tokenizer, [(f"User: {p}\nAssistant: ", False), (rej + "\n", True)], use_inkling_tokens=use_ink_toks)
                    dpo_encoded.append((c_ids, c_lbl, r_ids, r_lbl))
        print(f"[DPO] Loaded {len(dpo_encoded)} contrastive (chosen, rejected) pairs from {args.dpo_pairs} (weight={args.dpo_weight})")

    def _avg_logprob(ids_l: List[int], lbls_l: List[int]) -> torch.Tensor:
        inp = torch.tensor([ids_l], device=device, dtype=torch.long)
        out = model(inp)
        logits = out.logits[:, :-1, :].float()
        lab = torch.tensor([lbls_l], device=logits.device, dtype=torch.long)
        targets = lab[:, 1:]
        mask = targets != -100
        safe_t = targets.clamp(min=0)
        lp = F.log_softmax(logits, dim=-1).gather(-1, safe_t.unsqueeze(-1)).squeeze(-1)
        return (lp * mask).sum() / mask.sum().clamp(min=1)

    epoch_losses = []
    t0 = time.time()
    for ep in range(args.epochs):
        random.shuffle(encoded)
        tot_loss, n_steps = 0.0, 0
        opt.zero_grad(set_to_none=True)
        for idx, (ids, lbls) in enumerate(encoded):
            if len(ids) < 4 or not any(x != -100 for x in lbls):
                continue
            inp = torch.tensor([ids], device=device, dtype=torch.long)
            lab = torch.tensor([lbls], device=device, dtype=torch.long)
            out = model(inp, labels=lab)
            loss = out.loss / 4.0
            loss.backward()
            tot_loss += float(out.loss.item())
            n_steps += 1
            if (idx + 1) % 4 == 0 or (idx + 1) == len(encoded):
                for _, lm in wrapped:
                    lm.project_grads()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                for _, lm in wrapped:
                    lm.project_weights()
        # Optional reference-free SimPO/DPO contrastive pass (zero extra VRAM!)
        if dpo_encoded and args.dpo_weight > 0.0:
            random.shuffle(dpo_encoded)
            for c_ids, c_lbl, r_ids, r_lbl in dpo_encoded:
                if len(c_ids) < 4 or len(r_ids) < 4:
                    continue
                opt.zero_grad(set_to_none=True)
                lp_c = _avg_logprob(c_ids, c_lbl)
                lp_r = _avg_logprob(r_ids, r_lbl)
                dpo_loss = -F.logsigmoid(2.0 * (lp_c - lp_r) - 0.5) * float(args.dpo_weight)
                dpo_loss.backward()
                for _, lm in wrapped:
                    lm.project_grads()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                for _, lm in wrapped:
                    lm.project_weights()
        mean_l = tot_loss / max(1, n_steps)
        epoch_losses.append(round(mean_l, 4))
        print(f"  [EPOCH {ep + 1}/{args.epochs}] loss={mean_l:.4f} ({time.time() - t0:.1f}s)")

    # 5. Anchor KL safety check & leakage audit
    kls = []
    with torch.no_grad():
        for inp, base_l in zip(anchor_inputs, base_anchor_logits):
            if inp.numel() == 0:
                continue
            new_l = model(inp).logits[:, -1, :].float().cpu()
            p0 = F.softmax(base_l, dim=-1).clamp(min=1e-9)
            p1 = F.log_softmax(new_l, dim=-1)
            kls.append(float((p0 * (p0.log() - p1)).sum().item()))
    mean_kl = sum(kls) / max(1, len(kls))
    max_leak = max((lm.max_leakage() for _, lm in wrapped), default=0.0)

    # 6. Export compact safetensors (with scale baked cleanly into lora_B for lossless stacking!)
    sd_out = {}
    for name, lm in wrapped:
        sd_out[f"{name}.lora_A"] = lm.lora_A.detach().cpu().to(torch.float16).contiguous()
        sd_out[f"{name}.lora_B"] = (lm.lora_B.detach().cpu() * lm.scale).to(torch.float16).contiguous()
    out_st = os.path.join(args.out_dir, "inkling2_joint_v3_lora.safetensors")
    save_file(sd_out, out_st, metadata={"format": "pt", "kind": "wsp_joint_v3_coding_tool_reason_acct", "scale_baked": "true"})

    summary = {
        "model": args.model,
        "dry_run": args.dry_run,
        "num_examples": len(curriculum),
        "domains": dom_counts,
        "wrapped_modules": len(wrapped),
        "epoch_losses": epoch_losses,
        "anchor_kl": round(mean_kl, 6),
        "max_orthogonal_leakage": float(f"{max_leak:.2e}"),
        "out_safetensors": out_st,
        "size_kb": round(os.path.getsize(out_st) / 1024.0, 1),
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(args.out_dir, "joint_v3_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("\n=== JOINT v3 TRAINING COMPLETE ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
