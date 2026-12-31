"""Train low-rank factors while protecting a supplied activation basis."""

from __future__ import annotations


import math


import random


from typing import Any, Dict, List, Optional, Tuple

import torch

import torch.nn as nn

import torch.nn.functional as F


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


def build_joint_v3_curriculum(seed: int = 20261203) -> List[Dict[str, Any]]:
    """Each item is a list of `(text, trainable: bool)` spans so prompt, `<verify_pass1>`,
    and `<result>` tokens are strictly `-100`-masked while assistant reasoning, code,
    `<exec>` confirmations, and final answers receive clean gradients!"""
    rng = random.Random(seed)
    items: List[Dict[str, Any]] = []

    def add_single(prompt: str, answer: str, domain: str):
        items.append(
            {
                "domain": domain,
                "spans": [(f"User: {prompt}\nAssistant: ", False), (answer.strip() + "\n", True)],
            }
        )

    def add_twopass_py(
        prompt: str, code: str, ticket: str, result_str: str, final_ans: str, domain: str
    ):
        items.append(
            {
                "domain": domain,
                "spans": [
                    (f"User: {prompt}\nAssistant: ", False),
                    (f"<py>\n{code.strip()}\n</py>", True),
                    (
                        f'\n<verify_pass1>status="PASS1_OK" id="{ticket}" check="AST safe" -> Emit <exec>{ticket}</exec> to pass 2nd verification and run LIVE.</verify_pass1>\n',
                        False,
                    ),
                    (f"<exec>{ticket}</exec>", True),
                    (f"\n<result>[verified 2/2 LIVE via {ticket}] {result_str}</result>\n", False),
                    (final_ans.strip() + "\n", True),
                ],
            }
        )

    def add_twopass_recover(
        prompt: str,
        bad_tag: str,
        err_msg: str,
        good_code: str,
        ticket: str,
        result_str: str,
        final_ans: str,
    ):
        items.append(
            {
                "domain": "2pass_recover",
                "spans": [
                    (
                        f'User: {prompt}\nAssistant: {bad_tag}\n<verify_pass1>status="REJECTED" reason="{err_msg}"</verify_pass1>\n',
                        False,
                    ),
                    (f"<py>\n{good_code.strip()}\n</py>", True),
                    (
                        f'\n<verify_pass1>status="PASS1_OK" id="{ticket}" check="AST safe" -> Emit <exec>{ticket}</exec> to pass 2nd verification and run LIVE.</verify_pass1>\n',
                        False,
                    ),
                    (f"<exec>{ticket}</exec>", True),
                    (f"\n<result>[verified 2/2 LIVE via {ticket}] {result_str}</result>\n", False),
                    (final_ans.strip() + "\n", True),
                ],
            }
        )

    for k in range(18):
        v1, v2, v3 = (rng.randint(2, 9), rng.randint(2, 9), rng.randint(2, 9))
        extra_a, extra_b = (rng.randint(3, 12), rng.randint(3, 12))
        base_sum = v1 + v2 + v3
        sa = base_sum + extra_a
        sb = base_sum + extra_b
        ans = sa * 10 + sb
        p = f"Trace this Python code carefully without tools and give the exact printed integer:\n```python\nx = [{v1}, {v2}, {v3}]\ny = x\nx = x + [{extra_a}]\ny.append({extra_b})\nprint(sum(x) * 10 + sum(y))\n```"
        sol = f"Step-by-step trace:\n1. `y = x` aliases the same list `[{v1}, {v2}, {v3}]` (sum = {base_sum}).\n2. `x = x + [{extra_a}]` creates a NEW list for `x` -> `[{v1}, {v2}, {v3}, {extra_a}]` (sum = {sa}); `y` still points to the original list.\n3. `y.append({extra_b})` mutates the original list -> `[{v1}, {v2}, {v3}, {extra_b}]` (sum = {sb}).\n4. `sum(x) * 10 + sum(y) = {sa} * 10 + {sb} = {ans}`.\nFINAL: {ans}"
        add_single(p, sol, "coding_trace")
    for k in range(14):
        n = rng.randint(15, 95)
        div = rng.choice([3, 5, 7])
        tot = sum((i for i in range(1, n + 1) if i % div == 0))
        add_twopass_py(
            f"Use <py> to compute the sum of all integers from 1 to {n} divisible by {div}.",
            f"print(sum(i for i in range(1, {n + 1}) if i % {div} == 0))",
            "v1",
            str(tot),
            f"The sum of all integers from 1 to {n} divisible by {div} is {tot}.",
            "coding_2pass",
        )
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
    for k in range(12):
        a, b = (rng.randint(120, 890), rng.randint(110, 790))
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
        r1, r2 = (rng.randint(2, 12), rng.randint(13, 25))
        b_coef = -(r1 + r2)
        c_coef = r1 * r2
        items.append(
            {
                "domain": "tool_solve",
                "spans": [
                    (
                        f"User: Solve x^2 {b_coef:+d}*x {c_coef:+d} = 0 using <solve>.\nAssistant: ",
                        False,
                    ),
                    (f"<solve>x^2 {b_coef:+d}*x {c_coef:+d} = 0</solve>", True),
                    (f"\n<result>[{{'x': '{r1}'}}, {{'x': '{r2}'}}]</result>\n", False),
                    (f"The exact roots are x = {r1} and x = {r2}.\n", True),
                ],
            }
        )
    for k in range(12):
        key = f"proj_var_{k}"
        val = f"batch={rng.randint(10, 99)}, margin={rng.randint(15, 45)}%"
        items.append(
            {
                "domain": "tool_note_once",
                "spans": [
                    (
                        f"User: Save `{key}: {val}` with <note>, then stop cleanly without repeating the tag.\nAssistant: ",
                        False,
                    ),
                    (f"<note>{key}: {val}</note>", True),
                    (
                        f"\n<result>[verified 2/2 L11-W_notes] stored note '{key}' (active=1, salience=1.0)</result>\n",
                        False,
                    ),
                    (f"Saved note `{key}` (`{val}`). No further tags needed.\n", True),
                ],
            }
        )
    triples = [
        ("Red", "Blue", "Both"),
        ("Tea", "Coffee", "Blend"),
        ("Gold", "Silver", "Mixed"),
        ("Bolts", "Nuts", "Assorted"),
        ("Cats", "Dogs", "Both"),
        ("Pens", "Pencils", "Mixed"),
    ]
    for a_lbl, b_lbl, m_lbl in triples * 2:
        p = f"Three sealed crates are ALL mislabeled: '{a_lbl}', '{b_lbl}', and '{m_lbl}'. You pull ONE item from the crate labeled '{m_lbl}' and it is '{a_lbl}'. What MUST be inside the crate labeled '{b_lbl}'? Answer concisely and end with `FINAL: <label>`."
        sol = f"Since ALL crates are mislabeled and pulling from '{m_lbl}' gave '{a_lbl}', the '{m_lbl}' crate cannot hold '{m_lbl}', so it MUST hold all '{a_lbl}'. That leaves '{b_lbl}' and '{m_lbl}' for the crates labeled '{a_lbl}' and '{b_lbl}'. Because the crate labeled '{b_lbl}' cannot hold '{b_lbl}', it MUST hold '{m_lbl}'.\nFINAL: {m_lbl}"
        add_single(p, sol, "reason_deduction")
    cal_cases = [
        (
            "February 27, 2020",
            4,
            "2020 is divisible by 4 (not a century), so it is a leap year with 29 days in February: Feb 28 (+1), Feb 29 (+2), March 1 (+3), March 2 (+4).",
            "March 2",
        ),
        (
            "February 28, 2028",
            2,
            "2028 is a leap year (February has 29 days): Feb 29 (+1), March 1 (+2).",
            "March 1",
        ),
        (
            "February 27, 2023",
            4,
            "2023 is NOT a leap year (February has 28 days): Feb 28 (+1), March 1 (+2), March 2 (+3), March 3 (+4).",
            "March 3",
        ),
        (
            "February 28, 2000",
            3,
            "2000 is divisible by 400, so it IS a leap year (February has 29 days): Feb 29 (+1), March 1 (+2), March 2 (+3).",
            "March 2",
        ),
        (
            "February 28, 1900",
            3,
            "1900 is divisible by 100 but NOT 400, so it is NOT a leap year (February has 28 days): March 1 (+1), March 2 (+2), March 3 (+3).",
            "March 3",
        ),
        (
            "April 29, 2025",
            4,
            "April has 30 days: April 30 (+1), May 1 (+2), May 2 (+3), May 3 (+4).",
            "May 3",
        ),
    ]
    for dt_s, offs, exp, ans in cal_cases * 2:
        add_single(
            f"What date is exactly {offs} days after {dt_s}? Answer concisely and end with `FINAL: <Month Day>`.",
            f"{exp}\nFINAL: {ans}",
            "reason_calendar",
        )
    for k in range(12):
        small = rng.randint(3, 25) * 5
        diff = rng.randint(1, 6) * 100
        tot = diff + 2 * small
        p = f"A sensor and its cable together cost ${tot / 100:.2f}. The sensor costs ${diff / 100:.2f} more than the cable. How much does the cable cost in cents? End with `FINAL: <cents>`."
        sol = f"Let c be the cable cost in cents. Sensor = c + {diff}. Total: c + (c + {diff}) = {tot} -> 2c = {tot - diff} -> c = {small}.\nFINAL: {small}"
        add_single(p, sol, "reason_crt")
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
        p = f"Start cash=${start_cash}, equip=$0, debt=$0, equity=${start_cash}. Buy equipment for ${capex} cash (depreciation=${dep}/qtr). Sell {units} units at ${price} (cost ${ucost}/unit), fixed overhead=${overhead}. Compute Net Income and reconcile Ending Cash & Net Equipment using <acct>."
        acct_cmd = f"<acct>start_cash={start_cash} net_income={ni} dep={dep} capex={capex} start_equip=0 debt=0 start_equity={start_cash}</acct>"
        acct_res = f"[verified 2/2 DOUBLE-ENTRY] ending_cash={end_cash:.2f}, ending_net_equip={end_equip:.2f}, total_assets={end_eq:.2f}, ending_equity={end_eq:.2f}, liab_plus_equity={end_eq:.2f}, balanced=True (diff=0.00)"
        items.append(
            {
                "domain": "accounting_cashflow",
                "spans": [
                    (f"User: {p}\nAssistant: ", False),
                    (
                        f"Revenue = {units}*{price} = ${rev}; COGS = {units}*{ucost} = ${cogs}; Net Income = {rev} - {cogs} - {overhead} - {dep} = ${ni}. Now reconcile cash (adding back non-cash depreciation ${dep} and subtracting CapEx ${capex}):\n{acct_cmd}",
                        True,
                    ),
                    (f"\n<result>{acct_res}</result>\n", False),
                    (
                        f"Verified books: Net Income = ${ni}, Ending Cash = ${end_cash:.2f}, Ending Net Equipment = ${end_equip:.2f}, Total Assets = Equity = ${end_eq:.2f} (balanced=True).\n",
                        True,
                    ),
                ],
            }
        )
    rng.shuffle(items)
    return items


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
        V_forbidden: Optional[torch.Tensor] = None,
        U_strong: Optional[torch.Tensor] = None,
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
        self.register_buffer(
            "V_forb", V_forbidden.to(dev, dtype=torch.float32) if V_forbidden is not None else None
        )
        self.register_buffer(
            "U_str", U_strong.to(dev, dtype=torch.float32) if U_strong is not None else None
        )
        self.project_weights()

    @torch.no_grad()
    def project_weights(self):
        if self.V_forb is not None:
            self.lora_A.data.sub_(self.lora_A.data @ self.V_forb.T @ self.V_forb)

    @torch.no_grad()
    def project_grads(self):
        if self.lora_A.grad is not None and self.V_forb is not None:
            self.lora_A.grad.sub_(self.lora_A.grad @ self.V_forb.T @ self.V_forb)
        if self.lora_B.grad is not None and self.U_str is not None:
            g = self.lora_B.grad
            g.add_(0.2 * (self.U_str @ (self.U_str.T @ g)))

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
    tokenizer, spans: List[Tuple[str, bool]], max_len: int = 768, use_inkling_tokens: bool = False
) -> Tuple[List[int], List[int]]:
    ids: List[int] = []
    labels: List[int] = []
    for idx, (text, trainable) in enumerate(spans):
        t = text
        if use_inkling_tokens and idx == 0 and t.startswith("User: ") and ("\nAssistant: " in t):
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
    return (ids, labels)
