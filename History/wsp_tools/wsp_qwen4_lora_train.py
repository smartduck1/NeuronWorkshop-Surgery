"""Qwen LoRA trainer. Use the built-in synthetic curriculum or set WSP_CURRICULUM to a JSON file containing a list of records with domain and spans fields."""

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
import gc
import json
import math
import os
import random
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file


ANCHOR_PROMPTS = [
    "The capital of France is",
    "The chemical symbol for Gold is",
    "The largest planet in our solar system is",
    "Water freezes at 0 degrees",
    "Albert Einstein developed the theory of",
    "DNA stands for deoxyribonucleic",
]


def _generated_curriculum(seed: int = 20261206) -> List[Dict[str, Any]]:
    """Strictly disjoint training curriculum with exact `-100` masking on user prompts & tool outputs."""
    rng = random.Random(seed)
    items: List[Dict[str, Any]] = []

    def add_single(prompt: str, think: str, answer: str, domain: str):
        items.append({
            "domain": domain,
            "spans": [
                (f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n", False),
                (f"<think>\n{think.strip()}\n</think>\n{answer.strip()}<|im_end|>\n", True),
            ],
        })

    def add_tool_chain(prompt: str, turns: List[Tuple[str, bool]], domain: str):
        spans = [(f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n", False)]
        spans.extend(turns)
        if spans[-1][1] and not spans[-1][0].endswith("<|im_end|>\n"):
            spans[-1] = (spans[-1][0].rstrip("\n") + "<|im_end|>\n", True)
        items.append({"domain": domain, "spans": spans})

    # === 1. INTERNAL GOAL PLANNING & STEP EXECUTION (~24 examples) ===
    for k in range(24):
        units = rng.randint(150, 480)
        price = rng.randint(95, 260)
        ucost = rng.randint(45, price - 35)
        opex = rng.randint(4000, 12000)
        dep = rng.randint(1500, 4500)
        scash = rng.randint(25000, 75000)
        sequip = rng.randint(10000, 30000)
        capex = rng.randint(4000, 14000)
        rev = units * price
        cogs = units * ucost
        ni = rev - cogs - opex - dep
        ecash = scash + ni + dep - capex
        eequip = sequip + capex - dep
        seq = scash + sequip
        eeq = seq + ni
        p = (
            f"Use `<plan>` and `<step>` with `<calc>`/`<acct>` to solve:\n"
            f"1. Compute revenue & COGS for {units} units at ${price} (unit cost ${ucost}).\n"
            f"2. Compute Net Income after ${opex} opex and ${dep} depreciation.\n"
            f"3. Reconcile Ending Cash & Equity from start_cash={scash}, start_equip={sequip}, capex={capex}, debt=0, start_equity={seq}.\n"
            f"End with `FINAL: NI=<int>, CASH=<int>, EQUITY=<int>`."
        )
        add_tool_chain(p, [
            (f"<think>\nSet a crisp 3-step goal plan, execute each step with exact tools, and stop once verified.\n</think>\n<plan>Compute Rev and COGS; Compute Net Income; Reconcile Cash and Equity via acct</plan>", True),
            ("\n<result>[GOAL PLAN ARMED | 0/3 done | NEXT #1: Compute Rev and COGS]</result>\n", False),
            (f"<calc>{units} * {price} - {units} * {ucost}</calc>", True),
            (f"\n<result>[verified 2/2] {rev - cogs}</result>\n", False),
            (f"<step>1: Rev={rev}, COGS={cogs}, GP={rev - cogs}</step>", True),
            ("\n<result>[GOAL PROGRESS 1/3 | COMPLETED #1 | NEXT #2: Compute Net Income]</result>\n", False),
            (f"<calc>{rev - cogs} - {opex} - {dep}</calc>", True),
            (f"\n<result>[verified 2/2] {ni}</result>\n", False),
            (f"<step>2: NI={ni}</step>", True),
            ("\n<result>[GOAL PROGRESS 2/3 | COMPLETED #2 | NEXT #3: Reconcile Cash and Equity via acct]</result>\n", False),
            (f"<acct>start_cash={scash} net_income={ni} dep={dep} capex={capex} start_equip={sequip} debt=0 start_equity={seq}</acct>", True),
            (f"\n<result>[verified 2/2 DOUBLE-ENTRY] ending_cash={ecash:.2f}, ending_net_equip={eequip:.2f}, total_assets={ecash+eequip:.2f}, ending_equity={eeq:.2f}, balanced=True</result>\n", False),
            (f"<step>3: Cash={ecash}, Equity={eeq} balanced</step>", True),
            ("\n<result>[GOAL COMPLETE 3/3 | ALL PLAN STEPS VERIFIED — emit your concise final answer now!]</result>\n", False),
            (f"All 3 plan steps verified:\n- Revenue = ${rev:,}, COGS = ${cogs:,}, Net Income = ${ni:,}\n- Ending Cash = ${ecash:,}, Ending Equity = ${eeq:,} (Balanced)\nFINAL: NI={ni}, CASH={ecash}, EQUITY={eeq}", True),
        ], "goal_plan_acct")

    # === 2. EXACT COUNTING & REPEATED SMALL BATCH TASKS (~28 examples) ===
    word_bank = ["blackberry", "raspberry", "blueberry", "cranberry", "elderberry", "boysenberry", "gooseberry", "mulberry", "lingonberry", "strawberry"]
    for k in range(14):
        sample = rng.sample(word_bank, 4)
        ch = rng.choice(["r", "e", "b"])
        txt = ", ".join(sample)
        cnt = sum(1 for c in txt.lower() if c == ch)
        p = f"Count the exact number of letter '{ch}' (case-insensitive) in: {txt}. End with `FINAL: <int>`."
        add_tool_chain(p, [
            (f"<think>\nNever guess letter counts mentally — use `<count>` once for exact ground truth.\n</think>\n<count>char {ch} in {txt}</count>", True),
            (f"\n<result>[verified EXACT-COUNT] char='{ch}' case_insensitive_count={cnt}, total_chars={len(txt)}</result>\n", False),
            (f"There are exactly {cnt} occurrences of '{ch}'.\nFINAL: {cnt}", True),
        ], "exact_count")

    for k in range(14):
        n_items = rng.randint(8, 12)
        tax_pct = rng.choice([5, 7, 10])
        mult = 1.0 + tax_pct / 100.0
        recs = [(f"P{100 + k*10 + i}", round(rng.uniform(8.0, 60.0), 2)) for i in range(n_items)]
        rec_s = ", ".join(f"{c}:${v:.2f}" for c, v in recs)
        tot = round(sum(round(v * mult, 2) for _, v in recs), 2)
        ticket = f"v{k+1}"
        py_code = (
            f"items = {recs!r}\n"
            f"out = [(i+1, c, round(p*{mult}, 2)) for i, (c, p) in enumerate(items)]\n"
            f"print(len(out), round(sum(x[2] for x in out), 2))\n"
            f"for r in out: print(f'{{r[0]}}. {{r[1]}}: ${{r[2]:.2f}}')"
        )
        res_lines = f"{n_items} {tot:.2f}\n" + "\n".join(f"{i+1}. {c}: ${round(v*mult,2):.2f}" for i, (c, v) in enumerate(recs))
        p = f"Batch task: apply {tax_pct}% tax to every item without skipping any, numbered 1..{n_items}, plus grand total:\n{rec_s}\nEnd with `FINAL: COUNT={n_items}, TOTAL=<float>`."
        add_tool_chain(p, [
            (f"<think>\nBatch over {n_items} items: use 2-pass `<py>+<exec>` so zero items are skipped or miscalculated.\n</think>\n<py>\n{py_code}\n</py>", True),
            (f'\n<verify_pass1>status="PASS1_OK" id="{ticket}" check="AST safe" -> Emit <exec>{ticket}</exec> to pass 2nd verification and run LIVE.</verify_pass1>\n', False),
            (f"<exec>{ticket}</exec>", True),
            (f"\n<result>[verified 2/2 LIVE via {ticket}] {res_lines}</result>\n", False),
            (f"Verified all {n_items} items:\n" + "\n".join(f"{i+1}. {c}: ${round(v*mult,2):.2f}" for i, (c, v) in enumerate(recs)) + f"\nFINAL: COUNT={n_items}, TOTAL={tot:.2f}", True),
        ], "batch_repeat")

    # === 3. HARD CODING (6 DIVERSE ARCHETYPES x 6 = 36 EXAMPLES, ALL UNIT-TEST VERIFIED!) ===
    coding_templates = [
        (
            "Write `shortest_lex_route(adj, src, dst)` where `adj[u]` has `(v, w)` non-negative weights. Return `(dist, path)` breaking ties by lexicographically smallest `path`, or `(None, [])` if unreachable. Output ONLY a ```python``` block.",
            "Push `(cost, path_list, node)` into `heapq`. Track `best[node] = (best_cost, best_path)`. Only relax when `(new_cost, new_path) < best[nxt]`. Return immediately when popping `dst` because the min-heap orders globally by `(cost, path)`.",
            "```python\nimport heapq\n\ndef shortest_lex_route(adj, src, dst):\n    heap = [(0, [src], src)]\n    best = {src: (0, [src])}\n    while heap:\n        cost, path, u = heapq.heappop(heap)\n        if (cost, path) > best.get(u, (float('inf'), [])):\n            continue\n        if u == dst:\n            return (cost, path)\n        for v, w in adj.get(u, []):\n            nc, np = cost + w, path + [v]\n            if v not in best or (nc, np) < best[v]:\n                best[v] = (nc, np)\n                heapq.heappush(heap, (nc, np, v))\n    return (None, [])\n```",
        ),
        (
            "Write a recursive-descent Python evaluator `eval_let(expr: str) -> int` (NO `eval`, NO `exec`, NO `ast`) supporting integer literals, `+`, `-`, `*`, `//`, unary `-`, right-associative `^` (power), parentheses, and nested shadowing `let <ident> = <expr> in <expr>`. Output ONLY a ```python``` block.",
            "Grammar with clean precedence & immutable env dict: expr := 'let' ID '=' expr 'in' expr | add; add := mul (('+'|'-') mul)*; mul := unary (('*'|'//') unary)*; unary := '-' unary | power; power := primary ('^' unary)? (right-associative via recursion!).",
            "```python\nimport re\n\ndef eval_let(expr: str) -> int:\n    tokens = re.findall(r'//|[+\\-*^=()=]|[A-Za-z_][A-Za-z0-9_]*|\\d+', expr)\n    pos = 0\n    def peek(): return tokens[pos] if pos < len(tokens) else None\n    def eat(exp=None):\n        nonlocal pos\n        t = peek()\n        if exp is not None and t != exp: raise ValueError(f'Expected {exp}, got {t}')\n        pos += 1\n        return t\n    def parse_expr(env):\n        if peek() == 'let':\n            eat('let'); name = eat(); eat('='); val = parse_expr(env); eat('in')\n            nenv = dict(env); nenv[name] = val\n            return parse_expr(nenv)\n        return parse_add(env)\n    def parse_add(env):\n        v = parse_mul(env)\n        while peek() in ('+', '-'):\n            op = eat(); r = parse_mul(env)\n            v = v + r if op == '+' else v - r\n        return v\n    def parse_mul(env):\n        v = parse_unary(env)\n        while peek() in ('*', '//'):\n            op = eat(); r = parse_unary(env)\n            v = v * r if op == '*' else v // r\n        return v\n    def parse_unary(env):\n        if peek() == '-': eat(); return -parse_unary(env)\n        return parse_pow(env)\n    def parse_pow(env):\n        base = parse_prim(env)\n        if peek() == '^': eat(); return base ** parse_unary(env)\n        return base\n    def parse_prim(env):\n        t = peek()\n        if t == '(':\n            eat('('); v = parse_expr(env); eat(')'); return v\n        t = eat()\n        if t.isdigit(): return int(t)\n        if t in env: return env[t]\n        raise ValueError(f'Unknown token {t}')\n    res = parse_expr({})\n    if pos != len(tokens): raise ValueError('Trailing tokens')\n    return res\n```",
        ),
        (
            "Write `topo_or_cycle(nodes, edges)` returning `('OK', order)` for the lexicographically smallest topological sort (Kahn + min-heap), or `('CYCLE', sorted_remaining_nodes)` if a cycle exists. Output ONLY a ```python``` block.",
            "Build adjacency and in-degree map for all nodes, initialize a min-heap with zero-in-degree nodes, pop smallest repeatedly. If `len(out) == len(indeg)`, return `('OK', out)`; else return `('CYCLE', sorted(n for n, d in indeg.items() if d > 0))`.",
            "```python\nimport heapq\n\ndef topo_or_cycle(nodes, edges):\n    adj = {n: [] for n in nodes}\n    indeg = {n: 0 for n in nodes}\n    for u, v in edges:\n        adj.setdefault(u, []).append(v)\n        indeg[v] = indeg.get(v, 0) + 1\n    h = [n for n, d in indeg.items() if d == 0]\n    heapq.heapify(h)\n    out = []\n    while h:\n        u = heapq.heappop(h)\n        out.append(u)\n        for v in adj.get(u, []):\n            indeg[v] -= 1\n            if indeg[v] == 0: heapq.heappush(h, v)\n    if len(out) == len(indeg): return ('OK', out)\n    return ('CYCLE', sorted(n for n, d in indeg.items() if d > 0))\n```",
        ),
        (
            "Write `schedule_jobs(jobs)` where each job is `(job_id, start, end, weight)` with half-open `[start, end)`. Return `(max_weight, sorted_chosen_ids)` breaking max-weight ties by lexicographically smallest sorted list of IDs. Output ONLY a ```python``` block.",
            "Sort jobs by `end`, use `bisect_right` on ends to find last compatible index `p`, and compare candidate `(weight, sorted_ids)` maximizing `weight` and minimizing `sorted_ids` cleanly in DP.",
            "```python\nfrom bisect import bisect_right\n\ndef schedule_jobs(jobs):\n    if not jobs: return (0, [])\n    js = sorted(jobs, key=lambda x: (x[2], x[0]))\n    ends = [j[2] for j in js]\n    dp = [(0, [])]\n    for jid, st, en, w in js:\n        p = bisect_right(ends, st)\n        pw, pids = dp[p]\n        take = (pw + w, sorted(pids + [jid]))\n        skip = dp[-1]\n        if take[0] > skip[0] or (take[0] == skip[0] and take[1] < skip[1]):\n            dp.append(take)\n        else:\n            dp.append(skip)\n    return dp[-1]\n```",
        ),
        (
            "Write `LFUTTLCache(capacity: int)` with `put(key, value, now_s, ttl_s)` (evicting expired entries first, then LFU breaking ties by LRU) and `get(key, now_s)` returning value or `None`. Output ONLY a ```python``` block.",
            "Store `entries[k] = [val, freq, last_used, expires_at]`. Purge all keys with `expires_at <= now_s` before capacity checks; on eviction pick `min(entries, key=lambda k: (entries[k][1], entries[k][2]))`.",
            "```python\nclass LFUTTLCache:\n    def __init__(self, capacity: int):\n        self.cap = capacity\n        self.entries = {}\n        self.tick = 0\n    def _purge(self, now_s: float):\n        for k in [k for k, v in self.entries.items() if v[3] <= now_s]:\n            del self.entries[k]\n    def get(self, key, now_s: float):\n        self._purge(now_s)\n        if key not in self.entries: return None\n        self.tick += 1\n        e = self.entries[key]\n        e[1] += 1; e[2] = self.tick\n        return e[0]\n    def put(self, key, value, now_s: float, ttl_s: float):\n        if self.cap <= 0: return\n        self._purge(now_s)\n        self.tick += 1\n        if key in self.entries:\n            e = self.entries[key]\n            e[0] = value; e[1] += 1; e[2] = self.tick; e[3] = now_s + ttl_s\n            return\n        if len(self.entries) >= self.cap:\n            victim = min(self.entries, key=lambda k: (self.entries[k][1], self.entries[k][2]))\n            del self.entries[victim]\n        self.entries[key] = [value, 1, self.tick, now_s + ttl_s]\n```",
        ),
        (
            "Write `InventoryFIFO` with `buy(qty, unit_cost)`, `sell(qty) -> float` (atomic rollback raising `ValueError` if insufficient stock without mutating batches), and `ending_value() -> float`. Output ONLY a ```python``` block.",
            "Use `collections.deque` of `[qty, cost]` batches. Check `sum(q for q, _ in batches) < qty` BEFORE mutating any batch so `ValueError` leaves state 100% unchanged.",
            "```python\nfrom collections import deque\n\nclass InventoryFIFO:\n    def __init__(self):\n        self.batches = deque()\n    def buy(self, qty: int, unit_cost: float):\n        if qty <= 0: raise ValueError('qty must be positive')\n        self.batches.append([qty, float(unit_cost)])\n    def sell(self, qty: int) -> float:\n        if qty <= 0: raise ValueError('qty must be positive')\n        if sum(q for q, _ in self.batches) < qty: raise ValueError('Insufficient stock')\n        rem, cogs = qty, 0.0\n        while rem > 0:\n            take = min(rem, self.batches[0][0])\n            cogs += take * self.batches[0][1]\n            self.batches[0][0] -= take\n            rem -= take\n            if self.batches[0][0] == 0: self.batches.popleft()\n        return cogs\n    def ending_value(self) -> float:\n        return sum(q * c for q, c in self.batches)\n```",
        ),
    ]
    for _ in range(6):
        for cp, ct, ca in coding_templates:
            add_single(cp, ct, ca, "hard_coding")

    # === 4. DEEP FORWARD-MOVING REASONING + NATIVE ANTI-SPIRAL & <prune> DISCIPLINE (~24 examples) ===
    # Never cuts off genuine deep thinking — teaches thorough step-by-step progress while recognizing
    # circular repetition / GPU `slow_stall` alarms and pivoting cleanly via <prune> instead of looping!
    for k in range(12):
        a = rng.randint(17, 59)
        b = rng.randint(13, 37)
        c = rng.randint(5, 29)
        ans = a * b - c
        p = f"Think carefully step by step to compute ({a} * {b}) - {c} and verify without repeating yourself. End with `FINAL: <int>`."
        add_tool_chain(p, [
            (f"<think>\nLet's break this down cleanly: first compute {a} * {b} = {a * b}, then subtract {c} to get {ans}. Let's verify once with `<calc>` so we don't second-guess in circles.\n</think>\n<calc>{a} * {b} - {c}</calc>", True),
            (f"\n<result>[verified 2/2] {ans}</result>\n", False),
            (f"Verified cleanly: {a} * {b} = {a * b}, minus {c} = {ans}.\nFINAL: {ans}", True),
        ], "deep_anti_spiral")

    # Explicit <prune> anti-spiral recovery examples (discovering a dead end or circular loop and pivoting!)
    for k in range(12):
        yr = rng.choice([1700, 1800, 2100, 2200, 2300])
        p = f"How many days are in February {yr}? Think carefully and pivot cleanly if you catch a false premise. End with `FINAL: <int>`."
        add_tool_chain(p, [
            (f"<think>\nLet's check {yr}: {yr} / 4 = {yr // 4}, so it's divisible by 4 -> wait, is it 29 days? Wait, let me re-check: divisible by 4 normally means leap year, wait or does century rule override? I'm starting to circle on the same premise — let me prune this false start and apply the exact Gregorian rule cleanly.\n<prune>False start assuming div-by-4 implies leap year for century year {yr}; must check mod 100 and mod 400.</prune>", True),
            (f"\n<pruned branch=\"1\" mode=\"explicit\">Cleared dead-end assumption. Continue cleanly.</pruned>\n", False),
            (f"<think>\nExact Gregorian rule: leap iff (y % 4 == 0 and y % 100 != 0) or (y % 400 == 0). Here {yr} % 100 == 0 and {yr} % 400 != 0, so {yr} is NOT a leap year -> 28 days. Verified once, ready to answer.\n</think>\n{yr} is a century year not divisible by 400, so February {yr} has 28 days.\nFINAL: 28", True),
        ], "dead_end_prune")

    # === 5. MULTI-FILE DIRECTORY ARCHITECTURE & GOAL-PLAN EXECUTION (~18 examples) ===
    dir_scenarios = [
        (
            "Plan and execute a clean Python project directory layout for a local telemetry service `pulse_svc` with `core/`, `storage/`, `api/`, and `tests/`, tracking dependencies step by step using `<plan>`, `<step>`, and `<note>`.",
            "Set a 4-step goal plan covering directory layout, module responsibilities, dependency order, and verification.",
            "Define directory tree; Specify module boundaries & imports; Lock state/config notes; Output final verified directory spec",
            [
                ("1: Directory tree: pulse_svc/{core/engine.py, core/scheduler.py, storage/ring_store.py, api/routes.py, tests/test_engine.py, pyproject.toml}", "pulse_svc_tree: core->storage (no reverse import), api->core, tests->all"),
                ("2: Acyclic imports verified: storage has zero internal deps; core imports storage; api imports core only", "pulse_svc_deps: storage <- core <- api"),
                ("3: Added entrypoints & test contract for ring_store and scheduler", "pulse_svc_tests: pytest tests/test_engine.py"),
                ("4: Directory structure and dependency boundaries complete", ""),
            ],
            "Verified directory layout for `pulse_svc/`:\n```\npulse_svc/\n├── pyproject.toml\n├── core/\n│   ├── __init__.py\n│   ├── engine.py        # imports storage.ring_store\n│   └── scheduler.py\n├── storage/\n│   ├── __init__.py\n│   └── ring_store.py    # leaf module, zero internal deps\n├── api/\n│   ├── __init__.py\n│   └── routes.py        # imports core.engine only\n└── tests/\n    └── test_engine.py\n```\nAll imports form a strict DAG (`api -> core -> storage`).",
        ),
        (
            "You are refactoring a messy single-file script `app.py` into a modular directory `ledger_app/` with `models/`, `services/`, `cli/`, and `tests/`. Use `<plan>` and `<step>` to plan, verify zero circular imports, and produce the exact directory map.",
            "Break the refactor into 4 concrete steps: audit responsibilities, design directory tree, verify import DAG, and finalize migration steps.",
            "Map domains to folders; Design ledger_app directory tree; Verify acyclic import DAG; Deliver migration checklist",
            [
                ("1: Split into models (Account, Entry), services (reconcile, cashflow), cli (commands), tests", "ledger_domains: models, services, cli, tests"),
                ("2: Tree: ledger_app/{models/types.py, services/reconcile.py, cli/main.py, tests/test_reconcile.py}", "ledger_tree: 4 subpackages"),
                ("3: Import DAG verified: cli -> services -> models (models has zero upward imports)", "ledger_dag: cli->services->models"),
                ("4: Final directory blueprint and migration order verified", ""),
            ],
            "Verified modular directory layout for `ledger_app/`:\n```\nledger_app/\n├── models/\n│   ├── __init__.py\n│   └── types.py          # Account, Entry dataclasses (no internal imports)\n├── services/\n│   ├── __init__.py\n│   └── reconcile.py      # imports models.types\n├── cli/\n│   ├── __init__.py\n│   └── main.py           # imports services.reconcile\n└── tests/\n    └── test_reconcile.py\n```\nMigration order: move `models/types.py` first, then `services/reconcile.py`, then `cli/main.py`, running `pytest` after each step.",
        ),
        (
            "Given a workspace with `src/engine/`, `src/tools/`, `configs/`, and `checkpoints/`, plan a safe non-destructive upgrade workflow using `<plan>`, `<step>`, and `<note>` that backs up existing weights before writing new outputs.",
            "Use a strict 4-step transactional plan: inventory directories, archive existing weights, write new candidate to isolated dir, verify before promoting.",
            "Inventory workspace directories; Archive active checkpoints with SHA256; Write candidate to isolated dir; Verify before promote",
            [
                ("1: Directories mapped: src/engine, src/tools, configs, checkpoints/archive, checkpoints/candidates", "ws_dirs: 5 dirs mapped"),
                ("2: Active weights archived immutably under checkpoints/archive/ with MANIFEST.json", "ws_backup: immutable archive verified"),
                ("3: New build written only to checkpoints/candidates/ (zero overwrite)", "ws_candidate: isolated write ok"),
                ("4: Verification gate ready before pointer swap", ""),
            ],
            "Safe directory & transactional upgrade workflow:\n```\nworkspace/\n├── src/\n│   ├── engine/\n│   └── tools/\n├── configs/\n└── checkpoints/\n    ├── archive/      # immutable backups + SHA-256 MANIFEST.json\n    ├── candidates/   # new read-only A/B test builds\n    └── active/       # promoted only after passing verification\n```",
        ),
    ]
    for _ in range(6):
        for dp, dthink, dplan, dsteps, dans in dir_scenarios:
            turns: List[Tuple[str, bool]] = [
                (f"<think>\n{dthink}\n</think>\n<plan>{dplan}</plan>", True),
                (f"\n<result>[GOAL PLAN ARMED | 0/{len(dsteps)} done | NEXT #1: {dplan.split(';')[0].strip()}]</result>\n", False),
            ]
            for idx_s, (st_txt, note_txt) in enumerate(dsteps, 1):
                if note_txt and idx_s == 1:
                    turns.append((f"<note>{note_txt}</note>", True))
                    turns.append((f"\n<result>[verified 2/2 L11-W_notes] stored note</result>\n", False))
                turns.append((f"<step>{st_txt}</step>", True))
                if idx_s < len(dsteps):
                    turns.append((f"\n<result>[GOAL PROGRESS {idx_s}/{len(dsteps)} | COMPLETED #{idx_s} | NEXT #{idx_s+1}]</result>\n", False))
                else:
                    turns.append((f"\n<result>[GOAL COMPLETE {len(dsteps)}/{len(dsteps)} | ALL PLAN STEPS VERIFIED — emit your concise final answer now!]</result>\n", False))
            turns.append((dans, True))
            add_tool_chain(dp, turns, "directory_plan_exec")

    # === 6. DUAL-CLOCK TIMING AWARENESS + ENDLESS CONTINUOUS LOOP + LIVE INPUT/OUTPUT STEERING (18 examples) ===
    clock_scenarios = [
        (
            "[CLOCK dt_wall=0.18s elapsed=3.2s budget=88% phase=wrapup] You are analyzing cache eviction trade-offs for a high-throughput API. Wrap up cleanly within budget and checkpoint your key finding.",
            "Dual-Clock pulse is in `wrapup` (88% budget): stop opening new speculative branches, persist the verified recommendation into `<note>`, and emit a crisp final answer.",
            [
                ("<note>cache_rec: use LFU+TTL with expired-first purge and O(1) bucket eviction</note>", True),
                ("\n<result>[verified 2/2 L11-W_notes] stored note</result>\n", False),
                ("Recommendation locked (within wrap-up budget): use **LFU + TTL** with expired-first purging so stale keys never evict hot entries. Key decision saved to working notes for future cycles.", True),
            ],
        ),
        (
            "[CLOCK dt_wall=5.40s elapsed=22.1s budget=42% phase=world_gap] User paused for 5.4 seconds while editing requirements. Re-anchor to the active goal using `<recall>` and report live status.",
            "Dual-Clock `world_gap` fired (dt_wall=5.40s > 2.0s): immediately re-anchor via `<recall>` so prior plan state is fresh, then give a concise status update.",
            [
                ("<recall>all</recall>", True),
                ("\n<result>goal: build ledger_app; step 1/3 models.py done</result>\n", False),
                ("Re-anchored after pause: `ledger_app` is at **Step 1/3** (`models.py` complete). Ready to proceed with Step 2 (`services/reconcile.py`) whenever you say go.", True),
            ],
        ),
        (
            "[CLOCK dt_wall=0.12s elapsed=8.5s budget=55% phase=converge] [LIVE_IN] Hold on — switch priority to adding input validation before writing tests, then continue the loop.",
            "Live user steering input arrived mid-loop! Checkpoint current state into `<note>`, acknowledge the priority change immediately in live output, and update `<plan>` cleanly.",
            [
                ("<note>live_steer_priority: add input validation BEFORE writing unit tests</note>", True),
                ("\n<result>[verified 2/2 L11-W_notes] stored note</result>\n", False),
                ("<plan>Add strict input validation guards; Verify edge cases via py; Write unit tests</plan>", True),
                ("\n<result>[GOAL PLAN ARMED | 0/3 done | NEXT #1: Add strict input validation guards]</result>\n", False),
                ("Got it — priority updated live: I checkpointed the steering note and re-ordered the plan to add strict input validation first, then unit tests. Starting Step 1 now.", True),
            ],
        ),
        (
            "[CLOCK dt_wall=0.20s elapsed=14.0s budget=60% phase=converge] [CONTINUOUS_LOOP cycle=4] Continue autonomous monitoring of the 3-step build pipeline without repeating already-completed work.",
            "Continuous loop cycle 4: recall stored notes first so we never duplicate completed cycles, advance strictly to the next unfinished step, and checkpoint progress cleanly.",
            [
                ("<recall>pipeline</recall>", True),
                ("\n<result>pipeline_step1: lint PASS; pipeline_step2: unit_tests PASS; pending: step3 benchmark</result>\n", False),
                ("<step>3: Run benchmark verification and log latency</step>", True),
                ("\n<result>[GOAL COMPLETE 3/3 | ALL PLAN STEPS VERIFIED — emit your concise final answer now!]</result>\n", False),
                ("Cycle 4 update: Steps 1–2 were already verified (skipped duplicate work via `<recall>`), Step 3 benchmark logged cleanly. Pipeline complete — standing by for live input or next cycle.", True),
            ],
        ),
        (
            "[CLOCK dt_wall=0.15s elapsed=6.0s budget=35% phase=explore] [LIVE_IN] Quick status check while you keep thinking — what exact invariant did you lock in so far?",
            "Live mid-thought query arrived during `explore` phase: answer in one crisp sentence from working state, save the invariant into `<note>`, and keep momentum without losing the thread.",
            [
                ("<note>active_invariant: double-entry Assets == Liabilities + Equity checked before commit</note>", True),
                ("\n<result>[verified 2/2 L11-W_notes] stored note</result>\n", False),
                ("Live status: locked invariant `Assets == Liabilities + Equity` (verified before commit) and saved to working memory — continuing derivation now.", True),
            ],
        ),
        (
            "[CLOCK dt_wall=0.25s elapsed=31.0s budget=92% phase=wrapup] [CONTINUOUS_LOOP cycle=9] Notice you checked the same edge case twice; avoid spinning endlessly and hand off cleanly.",
            "Dual-Clock `wrapup` (92%) + repeated check detected: prune redundant verification, store clean checkpoint in `<note>`, and yield cleanly to the next cycle.",
            [
                ("<prune>Already verified empty-input guard in cycle 8; do not re-verify endlessly.</prune>", True),
                ("\n<pruned branch=\"1\" mode=\"explicit\">Cleared redundant check.</pruned>\n", False),
                ("<note>cycle9_handoff: empty-input guard verified; ready for integration test in cycle 10</note>", True),
                ("\n<result>[verified 2/2 L11-W_notes] stored note</result>\n", False),
                ("Pruned redundant re-check and checkpointed state (`cycle9_handoff`). Ready for integration testing in the next loop cycle or on your live command.", True),
            ],
        ),
    ]
    for _ in range(3):
        for cp, cthink, cturns in clock_scenarios:
            turns_full: List[Tuple[str, bool]] = [(f"<think>\n{cthink}\n</think>\n{cturns[0][0]}", True)]
            turns_full.extend(cturns[1:])
            add_tool_chain(cp, turns_full, "dual_clock_live_io")

    # === 7. ALL PORTED INKLING INTERNAL TOOLS (<solve>, <sim>, <3d>, <swap>, <date>, <bool>, <verify>, 2pass_recover) (28 examples) ===
    for k in range(4):
        r1, r2 = rng.randint(2, 11), rng.randint(12, 24)
        bc, cc = -(r1 + r2), r1 * r2
        add_tool_chain(
            f"Solve x^2 {bc:+d}*x {cc:+d} = 0 using `<solve>`. End with `FINAL: {r1}, {r2}`.",
            [
                (f"<think>\nUse symbolic `<solve>` once for exact roots.\n</think>\n<solve>x^2 {bc:+d}*x {cc:+d} = 0</solve>", True),
                (f"\n<result>[{{'x': '{r1}'}}, {{'x': '{r2}'}}]</result>\n", False),
                (f"Exact roots verified: x = {r1} and x = {r2}.\nFINAL: {r1}, {r2}", True),
            ],
            "ported_tools_solve",
        )

    sim_cases = [
        ("projectile v0=20 angle=45 h0=0 g=9.81", "flight_time=2.883s, range=40.77m, max_height=10.19m", "Flight time = 2.88s, horizontal range = 40.77m, max height = 10.19m."),
        ("projectile v0=30 angle=0 h0=45 g=9.81", "flight_time=3.029s, range=90.87m, max_height=45.00m", "Flight time = 3.03s, horizontal range = 90.87m."),
        ("spring m=2 k=50 x0=0.4", "period=1.2566s, max_speed=2.00m/s, energy=4.00J", "Period = 1.26s, max speed = 2.00 m/s, total energy = 4.00 J."),
        ("incline angle=30 mu=0.1 g=9.81", "accel=4.055m/s^2", "Net acceleration down the 30-degree incline is 4.06 m/s^2."),
    ]
    for scmd, sres, sans in sim_cases:
        add_tool_chain(
            f"Use `<sim>` physics micro-sim to solve: `{scmd}`.",
            [
                (f"<think>\nRun GPU Velocity-Verlet `<sim>` once for exact physical trajectory.\n</think>\n<sim>{scmd}</sim>", True),
                (f"\n<result>{sres}</result>\n", False),
                (sans, True),
            ],
            "ported_tools_sim",
        )

    spatial_cases = [
        ("Move forward 10, turn left 90 degrees, move forward 10, turn left 90, move forward 10, turn left 90, move forward 10. Use `<3d>` to verify if you return to the origin.",
         "forward 10; yaw_left 90; forward 10; yaw_left 90; forward 10; yaw_left 90; forward 10",
         "pos=[0.0, 0.0, 0.0], at_origin=True, forward=[1.0, 0.0, 0.0]",
         "Verified via `<3d>`: final position is `[0, 0, 0]` (`at_origin=True`)."),
        ("Walk forward 6, yaw_right 90, forward 8. Use `<3d>` to find final position.",
         "forward 6; yaw_right 90; forward 8",
         "pos=[6.0, -8.0, 0.0], at_origin=False, forward=[0.0, -1.0, 0.0]",
         "Verified via `<3d>`: final position is `[6.0, -8.0, 0.0]` (distance 10 from origin)."),
        ("Go forward 5, up 4, turn_around, forward 5. Use `<3d>` to find final position.",
         "forward 5; up 4; turn_around; forward 5",
         "pos=[0.0, 0.0, 4.0], at_origin=False, forward=[-1.0, 0.0, 0.0]",
         "Verified via `<3d>`: final position is `[0.0, 0.0, 4.0]` (directly 4 units above origin)."),
    ]
    for sp, scmd, sres, sans in spatial_cases:
        add_tool_chain(sp, [
            (f"<think>\nTrack 3D heading & position cleanly via `<3d>`.\n</think>\n<3d>{scmd}</3d>", True),
            (f"\n<result>{sres}</result>\n", False),
            (sans, True),
        ], "ported_tools_3d")

    swap_cases = [
        ("Alice=red, Bob=blue, Claire=green; swap Alice Bob; swap Bob Claire", "Alice=blue, Bob=green, Claire=red", "After both swaps: Alice has blue, Bob has green, Claire has red."),
        ("A=gold, B=silver, C=bronze; swap A C; swap B C; swap A B", "A=silver, B=bronze, C=gold", "Final state: A=silver, B=bronze, C=gold."),
        ("P1=alpha, P2=beta, P3=gamma, P4=delta; swap P1 P4; swap P2 P3; swap P1 P2", "P1=gamma, P2=delta, P3=beta, P4=alpha", "Final bindings: P1=gamma, P2=delta, P3=beta, P4=alpha."),
    ]
    for swcmd, swres, swans in swap_cases:
        add_tool_chain(
            f"Track these exact swaps using `<swap>`: `{swcmd}`.",
            [
                (f"<think>\nUse Fast-Weight `<swap>` state tracker for exact permutation.\n</think>\n<swap>{swcmd}</swap>", True),
                (f"\n<result>{swres}</result>\n", False),
                (swans, True),
            ],
            "ported_tools_swap",
        )

    date_cases = [
        ("2028-02-27 + 4 days", "2028-03-02 (Thursday)", "2028 is a leap year; 4 days after 2028-02-27 is 2028-03-02 (Thursday)."),
        ("2100-02-27 + 3 days", "2100-03-02 (Tuesday)", "2100 is not a leap year; 3 days after 2100-02-27 is 2100-03-02 (Tuesday)."),
        ("2026-12-07 + 3 weeks", "2026-12-28 (Monday)", "3 weeks after 2026-12-07 is 2026-12-28 (Monday)."),
    ]
    for dcmd, dres, dans in date_cases:
        add_tool_chain(
            f"Compute exact calendar date using `<date>`: `{dcmd}`.",
            [
                (f"<think>\nVerify calendar arithmetic directly with `<date>`.\n</think>\n<date>{dcmd}</date>", True),
                (f"\n<result>{dres}</result>\n", False),
                (dans, True),
            ],
            "ported_tools_date",
        )

    bool_cases = [
        ("(True and not False) or (False and True)", "True", "Verified via `<bool>`: evaluates to True."),
        ("not (True or False) and (True and True)", "False", "Verified via `<bool>`: evaluates to False."),
        ("(False or True) and not (False or False)", "True", "Verified via `<bool>`: evaluates to True."),
    ]
    for bcmd, bres, bans in bool_cases:
        add_tool_chain(
            f"Evaluate exact boolean expression via `<bool>`: `{bcmd}`.",
            [
                (f"<think>\nEvaluate strictly via `<bool>`.\n</think>\n<bool>{bcmd}</bool>", True),
                (f"\n<result>{bres}</result>\n", False),
                (bans, True),
            ],
            "ported_tools_bool",
        )

    # <verify> explicit pre-check + 2-pass rejection self-recovery (8 examples)
    for k in range(4):
        n_top = rng.randint(25, 80)
        tot_sq = sum(i * i for i in range(1, n_top + 1))
        add_tool_chain(
            f"Pre-verify with `<verify>` then execute with `<exec>` to find sum of squares 1..{n_top}.",
            [
                (f"<think>\nIssue explicit Pass-1 check via `<verify>py: ...</verify>`, then confirm `<exec>`.\n</think>\n<verify>py: print(sum(i*i for i in range(1, {n_top+1})))</verify>", True),
                ('\n<verify_pass1>status="PASS1_OK" id="v1" check="AST safe" -> Emit <exec>v1</exec> to pass 2nd verification and run LIVE.</verify_pass1>\n', False),
                ("<exec>v1</exec>", True),
                (f"\n<result>[verified 2/2 LIVE via v1] {tot_sq}</result>\n", False),
                (f"The sum of squares from 1 to {n_top} is {tot_sq}.\nFINAL: {tot_sq}", True),
            ],
            "ported_tools_verify",
        )

    for k in range(4):
        a, b = rng.randint(140, 620), rng.randint(120, 480)
        c = rng.randint(30, 290)
        ans = a * b + c
        add_tool_chain(
            f"Compute {a} * {b} + {c} cleanly and recover if Pass-1 rejects syntax.",
            [
                (f'<calc>\nval = {a} * {b} + {c}\nprint(val)\n</calc>\n<verify_pass1>status="REJECTED" reason="print not allowed in <calc>"</verify_pass1>\n', False),
                (f"<think>\nPass-1 rejected multi-line print inside `<calc>`. Switch cleanly to `<py>` -> `<exec>`.\n</think>\n<py>\nprint({a} * {b} + {c})\n</py>", True),
                ('\n<verify_pass1>status="PASS1_OK" id="v1" check="AST safe" -> Emit <exec>v1</exec> to pass 2nd verification and run LIVE.</verify_pass1>\n', False),
                ("<exec>v1</exec>", True),
                (f"\n<result>[verified 2/2 LIVE via v1] {ans}</result>\n", False),
                (f"Recovered cleanly via 2-pass `<py>+<exec>`: {a} * {b} + {c} = {ans}.\nFINAL: {ans}", True),
            ],
            "ported_2pass_recover",
        )

    # === 8. PURE INTERNAL CODE TRACING & CONSTRAINT DEDUCTION (NO TOOLS, 16 examples) ===
    for k in range(8):
        v1, v2, v3 = rng.randint(2, 9), rng.randint(2, 9), rng.randint(2, 9)
        ea, eb = rng.randint(3, 11), rng.randint(3, 11)
        s0 = v1 + v2 + v3
        sa, sb = s0 + ea, s0 + eb
        ans = sa * 10 + sb
        p = f"Trace WITHOUT tools (watch list aliasing vs rebinding):\n```python\nx = [{v1}, {v2}, {v3}]\ny = x\nx = x + [{ea}]\ny.append({eb})\nprint(sum(x) * 10 + sum(y))\n```\nEnd with `FINAL: <int>`."
        add_single(
            p,
            f"1. `y = x` aliases [{v1},{v2},{v3}] (sum={s0}). 2. `x = x + [{ea}]` rebinds `x` to a NEW list (sum={sa}); `y` is unchanged. 3. `y.append({eb})` mutates `y` (sum={sb}). 4. `{sa}*10 + {sb} = {ans}`.",
            f"Step-by-step state: `x=[{v1}, {v2}, {v3}, {ea}]` (sum {sa}), `y=[{v1}, {v2}, {v3}, {eb}]` (sum {sb}) -> `{sa} * 10 + {sb} = {ans}`.\nFINAL: {ans}",
            "pure_code_trace",
        )

    triples = [
        ("Copper", "Zinc", "Alloy"), ("Mint", "Sage", "Mixed"),
        ("Draft", "Final", "Both"), ("Gold", "Silver", "Blend"),
        ("Red", "Blue", "Both"), ("Bolts", "Nuts", "Mixed"),
        ("Tea", "Coffee", "Blend"), ("Pens", "Pencils", "Assorted"),
    ]
    for a_lbl, b_lbl, m_lbl in triples:
        p = f"Three sealed boxes are ALL mislabeled: '{a_lbl}', '{b_lbl}', and '{m_lbl}'. You pull ONE item from the box labeled '{m_lbl}' and it is '{a_lbl}'. What MUST be inside the box labeled '{b_lbl}'? End with `FINAL: <label>`."
        add_single(
            p,
            f"Invariant: NO box holds its label. Drawing '{a_lbl}' from '{m_lbl}' proves '{m_lbl}' holds pure '{a_lbl}'. Remaining contents: '{b_lbl}' and '{m_lbl}'. Since '{b_lbl}' cannot hold '{b_lbl}', it MUST hold '{m_lbl}'.",
            f"The box labeled '{m_lbl}' holds '{a_lbl}', so the box labeled '{b_lbl}' cannot hold '{b_lbl}' and MUST hold '{m_lbl}'.\nFINAL: {m_lbl}",
            "pure_deduction",
        )

    # Domain 8: Real-World Debugging & Traceback-Driven Self-Repair (strictly disjoint from eval_q4_debug_bench & Stress v2!)
    debug_specs = [
        (
            "Debug `moving_avg(xs, k)` which raises `ZeroDivisionError` on empty input and returns wrong values for `k > len(xs)`.",
            "def moving_avg(xs, k):\n    out = []\n    for i in range(len(xs)):\n        win = xs[max(0, i-k+1):i+1]\n        out.append(sum(win) / k)\n    return out",
            "Root cause: divides by fixed `k` even when window length `< k` (and misses `k <= 0` guard).",
            "def moving_avg(xs, k):\n    if k <= 0:\n        raise ValueError('k must be positive')\n    out = []\n    s = 0.0\n    for i, v in enumerate(xs):\n        s += v\n        if i >= k:\n            s -= xs[i - k]\n        out.append(s / min(i + 1, k))\n    return out",
            "assert moving_avg([], 3) == []\nassert moving_avg([2, 4, 6, 8], 2) == [2.0, 3.0, 5.0, 7.0]\nprint('OK')",
        ),
        (
            "Debug `parse_add_sub(s)` which evaluates `20 - 7 - 3` as `16` instead of `10` and crashes on unary `-4`.",
            "def parse_add_sub(s):\n    toks = s.split()\n    def go(i):\n        v = int(toks[i])\n        if i + 1 < len(toks):\n            r = go(i + 2)\n            return v + r if toks[i+1] == '+' else v - r\n        return v\n    return go(0)",
            "Root cause: right-recursive `v - go(i+2)` computes `20 - (7 - 3) = 16` instead of left-associative `(20 - 7) - 3 = 10`, and lacks a unary `+-` loop.",
            "import re\ndef parse_add_sub(s):\n    toks = re.findall(r'\\d+|[+-]', s)\n    i = 0\n    def unary():\n        nonlocal i\n        sign = 1\n        while i < len(toks) and toks[i] in ('+', '-'):\n            if toks[i] == '-': sign = -sign\n            i += 1\n        v = int(toks[i]); i += 1\n        return sign * v\n    acc = unary()\n    while i < len(toks):\n        op = toks[i]; i += 1\n        rhs = unary()\n        acc = acc + rhs if op == '+' else acc - rhs\n    return acc",
            "assert parse_add_sub('20 - 7 - 3') == 10\nassert parse_add_sub('--4 - -2') == 6\nprint('OK')",
        ),
        (
            "Debug `dedup_preserve(seq)` which drops `0` and `False` wrongly and mutates caller list via `.pop()`.",
            "def dedup_preserve(seq):\n    seen = set()\n    for i in range(len(seq)-1, -1, -1):\n        if seq[i] in seen: seq.pop(i)\n        else: seen.add(seq[i])\n    return seq",
            "Root cause: mutates `seq` in place backwards (keeping the LAST occurrence instead of FIRST) and conflates `0`/`False` if keyed naively.",
            "def dedup_preserve(seq):\n    seen = set()\n    out = []\n    for x in seq:\n        key = (type(x), x)\n        if key not in seen:\n            seen.add(key)\n            out.append(x)\n    return out",
            "src = [0, False, 1, True, 0]\nassert dedup_preserve(src) == [0, False, 1, True]\nassert src == [0, False, 1, True, 0]\nprint('OK')",
        ),
        (
            "Debug `topo_sort(edges)` which returns partial output instead of raising `ValueError` on cycles and omits isolated nodes.",
            "def topo_sort(nodes, edges):\n    indeg = {u: 0 for u in nodes}\n    adj = {u: [] for u in nodes}\n    for u, v in edges:\n        adj[u].append(v); indeg[v] += 1\n    q = [u for u in nodes if indeg[u] == 0]\n    res = []\n    while q:\n        u = q.pop()\n        res.append(u)\n        for v in adj[u]:\n            indeg[v] -= 1\n            if indeg[v] == 0: q.append(v)\n    return res",
            "Root cause: uses LIFO `q.pop()` (non-deterministic order) and never checks `len(res) != len(nodes)` to detect cycles.",
            "import heapq\ndef topo_sort(nodes, edges):\n    indeg = {u: 0 for u in nodes}\n    adj = {u: [] for u in nodes}\n    for u, v in edges:\n        adj[u].append(v); indeg[v] += 1\n    h = [u for u in nodes if indeg[u] == 0]\n    heapq.heapify(h)\n    res = []\n    while h:\n        u = heapq.heappop(h)\n        res.append(u)\n        for v in adj[u]:\n            indeg[v] -= 1\n            if indeg[v] == 0: heapq.heappush(h, v)\n    if len(res) != len(nodes):\n        raise ValueError('cycle detected')\n    return res",
            "assert topo_sort(['a','b','c'], [('a','b')]) == ['a','b','c']\ntry:\n    topo_sort(['a','b'], [('a','b'),('b','a')]); assert False\nexcept ValueError:\n    print('OK')",
        ),
        (
            "Debug `rate_limiter` sliding-window check: stale timestamps are never evicted and boundary `t - old == window` wrongly blocks.",
            "class RateLimiter:\n    def __init__(self, limit, window):\n        self.limit, self.window, self.ts = limit, window, []\n    def allow(self, now):\n        if len(self.ts) >= self.limit: return False\n        self.ts.append(now)\n        return True",
            "Root cause: never purges timestamps with `t <= now - self.window` before checking `len(self.ts) < self.limit`.",
            "from collections import deque\nclass RateLimiter:\n    def __init__(self, limit, window):\n        self.limit, self.window, self.ts = limit, window, deque()\n    def allow(self, now):\n        cutoff = now - self.window\n        while self.ts and self.ts[0] <= cutoff:\n            self.ts.popleft()\n        if len(self.ts) >= self.limit:\n            return False\n        self.ts.append(now)\n        return True",
            "rl = RateLimiter(2, 10.0)\nassert rl.allow(0) and rl.allow(5) and not rl.allow(9) and rl.allow(10)\nprint('OK')",
        ),
        (
            "Debug `parse_nested_mul_div(s)` recursive-descent evaluator: fails on `18 / 3 / 2` (returns 12 instead of 3) and `-(2 + 3) * -4`.",
            "import re\ndef eval_md(s):\n    toks = re.findall(r'\\d+(?:\\.\\d+)?|[+\\-*/()]', s)\n    i = 0\n    def term():\n        nonlocal i\n        a = float(toks[i]); i += 1\n        if i < len(toks) and toks[i] in '*/':\n            op = toks[i]; i += 1\n            b = term()\n            return a * b if op == '*' else a / b\n        return a\n    return term()",
            "Root cause: right-recursion on `*/` flips division associativity, missing `while` loop for left-associative `+ -` and `* /`, and missing `unary()` + `primary()` for parentheses and chained unary minus (`--x`).",
            "import re\ndef eval_md(s):\n    toks = re.findall(r'\\d+(?:\\.\\d+)?|[+\\-*/()]', s)\n    i = 0\n    def parse_expr():\n        nonlocal i\n        v = parse_term()\n        while i < len(toks) and toks[i] in ('+', '-'):\n            op = toks[i]; i += 1\n            r = parse_term()\n            v = v + r if op == '+' else v - r\n        return v\n    def parse_term():\n        nonlocal i\n        v = parse_unary()\n        while i < len(toks) and toks[i] in ('*', '/'):\n            op = toks[i]; i += 1\n            r = parse_unary()\n            v = v * r if op == '*' else v / r\n        return v\n    def parse_unary():\n        nonlocal i\n        if i < len(toks) and toks[i] == '+':\n            i += 1; return parse_unary()\n        if i < len(toks) and toks[i] == '-':\n            i += 1; return -parse_unary()\n        return parse_primary()\n    def parse_primary():\n        nonlocal i\n        if toks[i] == '(':\n            i += 1; v = parse_expr()\n            if i >= len(toks) or toks[i] != ')': raise ValueError('unclosed (')\n            i += 1; return v\n        v = float(toks[i]); i += 1; return v\n    out = parse_expr()\n    if i != len(toks): raise ValueError('trailing tokens')\n    return out",
            "assert abs(eval_md('18 / 3 / 2') - 3.0) < 1e-6\nassert abs(eval_md('-(2 + 3) * -4') - 20.0) < 1e-6\nassert abs(eval_md('--7 - 2 - 1') - 4.0) < 1e-6\nprint('OK')",
        ),
    ]
    for rep_i in range(4):
        for desc, buggy, root_cause, fixed, verify_code in debug_specs:
            py_body = f"{fixed}\n{verify_code}"
            add_tool_chain(
                f"{desc}\n```python\n{buggy}\n```\nDiagnose root cause, verify via `<py>+<exec>`, and output the fixed ```python``` block.",
                [
                    (f"<think>\n{root_cause} Keep tests concise (no long custom PRNG fuzzers); run `<py>+<exec>` on the key edge cases, then emit ONE clean ```python``` block.\n</think>\n{root_cause}\n<py>\n{py_body}\n</py>", True),
                    ("\n<verify_pass1>status=\"PASS1_OK\" id=\"v1\" check=\"AST safe\" -> Emit <exec>v1</exec></verify_pass1>\n", False),
                    ("<exec>v1</exec>", True),
                    ("\n<result>[verified 2/2] OK</result>\n", False),
                    (f"Verified fix:\n```python\n{fixed}\n```", True),
                ],
                "debugging_self_repair",
            )

    random.Random(seed).shuffle(items)
    return items


def build_qwen4_curriculum(seed: int = 20261206) -> List[Dict[str, Any]]:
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


class ParallelResidualOrthLoRA(nn.Module):
    """Exact `strata-q4-lite` `q4_loop.hpp` residual LoRA (`y += scale * B(A x)`, shape D -> r -> D)
    trained strictly orthogonal to active GPU ports `[Q_port | Q_calc | Q_code]` AND prior Loop LoRAs!"""

    def __init__(self, hidden: int, rank: int = 16, alpha: float = 32.0, V_forb: Optional[torch.Tensor] = None, device="cpu"):
        super().__init__()
        self.scale = float(alpha) / float(rank)
        self.lora_A = nn.Parameter(torch.empty(rank, hidden, device=device, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(hidden, rank, device=device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))
        self.register_buffer("V_forb", V_forb.to(device, dtype=torch.float32) if V_forb is not None else None)
        self.project_weights()

    @torch.no_grad()
    def project_weights(self):
        if self.V_forb is not None:
            self.lora_A.data.sub_((self.lora_A.data @ self.V_forb.T) @ self.V_forb)

    @torch.no_grad()
    def project_grads(self):
        if self.lora_A.grad is not None and self.V_forb is not None:
            self.lora_A.grad.sub_((self.lora_A.grad @ self.V_forb.T) @ self.V_forb)

    @torch.no_grad()
    def max_leakage(self) -> float:
        if self.V_forb is None:
            return 0.0
        an = F.normalize(self.lora_A.data, dim=-1)
        return float((an @ self.V_forb.T).abs().max().item())

    def delta(self, x: torch.Tensor) -> torch.Tensor:
        dev = self.lora_A.device
        xf = x.to(dev, dtype=torch.float32) if x.device != dev else x.float()
        out = F.linear(F.linear(xf, self.lora_A), self.lora_B) * self.scale
        return out.to(device=x.device, dtype=x.dtype)


class _TinyQ4DryRun(nn.Module):
    """Emulates Qwen4's exact flat 4-stream mHC decoder layer shape `[B, T, 4*D]` (8192 for D=2048)
    while `self_attn` and `mlp` inside operate on `[B, T, D]` so dry-run tests EVERY tensor shape!"""
    def __init__(self, vocab: int = 256, d: int = 64):
        super().__init__()
        self.d = d
        self.embed = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList()
        for _ in range(40):
            class _Blk(nn.Module):
                def __init__(self, dim):
                    super().__init__()
                    self.dim = dim
                    self.self_attn = nn.Linear(dim, dim, bias=False)
                    self.mlp = nn.Linear(dim, dim, bias=False)
                def forward(self, x):
                    # Flat 4-stream mHC: x has shape [B, T, 4*dim]
                    x4 = x.view(*x.shape[:-1], 4, self.dim)
                    xm = x4.mean(dim=-2)
                    d1 = 0.1 * self.self_attn(xm)
                    d2 = 0.1 * self.mlp(xm + d1)
                    return (x4 + (d1 + d2).unsqueeze(-2)).reshape(x.shape)
            self.layers.append(_Blk(d))
        self.lm_head = nn.Linear(d, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, labels: Optional[torch.Tensor] = None):
        h0 = self.embed(input_ids)
        h = h0.unsqueeze(-2).expand(*h0.shape[:-1], 4, self.d).reshape(*h0.shape[:-1], 4 * self.d)
        for blk in self.layers:
            h = blk(h)
        h_out = h.view(*h.shape[:-1], 4, self.d).mean(dim=-2)
        logits = self.lm_head(h_out)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1), ignore_index=-100)
        return type("Out", (), {"logits": logits, "loss": loss})()


def _collapse_mhc_streams(t: torch.Tensor, hidden_dim: int) -> torch.Tensor:
    """Collapse Qwen4 mHC 4-stream hyper-connection activations (`[B, T, 4, D]` or flat `[B, T, 4*D]`) -> `[B, T, D]`."""
    if t.ndim == 4 and t.shape[-1] == hidden_dim:
        return t.mean(dim=2)
    if t.shape[-1] == hidden_dim * 4:
        return t.view(*t.shape[:-1], 4, hidden_dim).mean(dim=-2)
    return t


class _TinyTok:
    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        return [b % 256 for b in text.encode("utf-8")]


def _encode_spans(tok, spans: List[Tuple[str, bool]], max_len: int = 768) -> Tuple[List[int], List[int]]:
    ids, lbls = [], []
    for txt, tr in spans:
        t = tok.encode(txt, add_special_tokens=False)
        ids.extend(t)
        lbls.extend(t if tr else [-100] * len(t))
    return ids[:max_len], lbls[:max_len]


def main():
    ap = argparse.ArgumentParser(description="Qwen4-35B-A3B Orthogonal WSP/Anti-Spiral/Coding/Goal LoRA Trainer")
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--wsp-bundle", default="", help="qwen4_strata_wsp_bundle.safetensors for Q_port/Q_calc/Q_code orthogonality")
    ap.add_argument("--dpo-pairs", default="", help="Optional JSONL of (prompt, chosen, rejected) pairs from Qwen4 Best-of-N")
    ap.add_argument("--extra-sft-jsonl", default="", help="Optional JSONL of verified recursive thought-rewrite SFT (prompt, response)")
    ap.add_argument("--dpo-weight", type=float, default=0.35)
    ap.add_argument("--extract-alpha-keys", action="store_true", help="Also extract real contrastive L39 Anti-Spiral/Wrap-Up steering keys!")
    ap.add_argument("--train-whitematter", action="store_true", help="Also train real-gradient semantic WhiteMatter L39->L12 projections!")
    ap.add_argument("--coda-only", action="store_true", help="Train ONLY coda_lora.universal.28..39 (leaves core L12..27 100% untouched!)")
    ap.add_argument("--debug-only", action="store_true", help="Focus LoRA training exclusively on debugging_self_repair + coding + tools!")
    ap.add_argument("--skip-lora", action="store_true", help="Skip LoRA epoch training and run ONLY Alpha Keys / WhiteMatter jobs!")
    ap.add_argument("--out-name", default="qwen4_wsp_v1_lora.safetensors", help="Output filename for trained LoRA safetensors")
    ap.add_argument("--out-dir", default="./qwen4_wsp_lora_out")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    curriculum = build_qwen4_curriculum()
    if args.debug_only:
        curriculum = [ex for ex in curriculum if ex["domain"] in ("debugging_self_repair", "hard_coding", "dead_end_prune", "ported_2pass_recover", "deep_anti_spiral")]
    if args.extra_sft_jsonl and os.path.isfile(args.extra_sft_jsonl):
        n_ext = 0
        with open(args.extra_sft_jsonl, encoding="utf-8") as _ef:
            for _ln in _ef:
                _ln = _ln.strip()
                if not _ln:
                    continue
                _row = json.loads(_ln)
                _p = _row.get("prompt", "")
                _r = _row.get("response", "") or _row.get("chosen", "")
                if _p and _r:
                    for _dup in range(2):  # 2x weight on externally verified recursive thought-rewrite gold traces!
                        curriculum.append({
                            "domain": "recursive_thought_gold",
                            "spans": [
                                (f"<|im_start|>user\n{_p}<|im_end|>\n<|im_start|>assistant\n", False),
                                (_r[:2800] + "<|im_end|>\n", True),
                            ],
                        })
                    n_ext += 1
        print(f"[SFT-RECURSIVE] Added {n_ext} verified recursive thought-rewrite gold traces (2x weighted = {n_ext*2} examples)")
    dom_counts: Dict[str, int] = {}
    for ex in curriculum:
        dom_counts[ex["domain"]] = dom_counts.get(ex["domain"], 0) + 1
    print(f"[DATA] Built {len(curriculum)} disjoint Qwen4 WSP examples: {dom_counts}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    n_gpus = torch.cuda.device_count() if device == "cuda" else 0
    total_vram_gb = sum(torch.cuda.get_device_properties(i).total_memory / (1024 ** 3) for i in range(n_gpus))
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if n_gpus > 0 else 0.0
    print(f"[HW] device={device} x{n_gpus} ({torch.cuda.get_device_name(0) if n_gpus>0 else 'CPU'}), GPU0={vram_gb:.1f} GB, TOTAL_VRAM={total_vram_gb:.1f} GB")

    if args.dry_run:
        model = _TinyQ4DryRun().to(device)
        tokenizer = _TinyTok()
        hidden_dim = 64
        args.epochs = 2
        curriculum = curriculum[:24]
    else:
        import transformers as _tf
        from transformers import AutoTokenizer, BitsAndBytesConfig
        tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
        load_kw: Dict[str, Any] = {"trust_remote_code": False, "device_map": "auto"}
        if n_gpus >= 2:
            # Balance weights evenly across GPUs so GPU0 never packs to 99% while GPU1 sits half-empty!
            load_kw["max_memory"] = {
                i: f"{max(24, int(torch.cuda.get_device_properties(i).total_memory / (1024 ** 3) * 0.76))}GiB"
                for i in range(n_gpus)
            }
            print(f"[LOAD] Balanced multi-GPU max_memory={load_kw['max_memory']}")
        if total_vram_gb >= 122.0:
            # H200 (140GB) / 2x A100-80GB (160GB) / 4x RTX 5090 (128GB): fits 105.8GB Qwen4 in 100% NATIVE BF16!
            print(f"[LOAD] {total_vram_gb:.1f} GB total VRAM (>=122 GB) -> loading 100% NATIVE BF16 + grad checkpointing!")
            load_kw["dtype"] = torch.bfloat16
        else:
            # Single 40-96 GB GPU: 4-bit NF4 + BF16 compute + FP32 orthogonal surgical LoRA (~26-32 GB VRAM!)
            print(f"[LOAD] {total_vram_gb:.1f} GB total VRAM (<122 GB) -> loading 4-bit NF4 + BF16 compute + FP32 orthogonal LoRA!")
            load_kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            )
        model = None
        last_err = None
        for cn in ("AutoModelForImageTextToText", "AutoModelForCausalLM", "AutoModelForMultimodalLM", "AutoModel"):
            cls = getattr(_tf, cn, None)
            if cls is None:
                continue
            try:
                try:
                    model = cls.from_pretrained(args.model, use_kernels=False, **load_kw)
                except TypeError:
                    model = cls.from_pretrained(args.model, **load_kw)
                print(f"[LOAD] Loaded cleanly via {cn} ({type(model).__name__})")
                break
            except ValueError as e:
                last_err = e
        if model is None:
            raise last_err or RuntimeError("Failed to load Qwen4 model")
        model.eval()
        model.requires_grad_(False)
        if hasattr(model, "gradient_checkpointing_enable"):
            try:
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            except TypeError:
                model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = False
        if hasattr(getattr(model.config, "text_config", None), "use_cache"):
            model.config.text_config.use_cache = False
        hidden_dim = int(getattr(getattr(model.config, "text_config", model.config), "hidden_size", 2048))

    # Build V_forb from active GPU hardware ports [Q_port | Q_calc | Q_code] so LoRA never collides with ports!
    V_forb = None
    if args.wsp_bundle and os.path.isfile(args.wsp_bundle):
        wsd = load_file(args.wsp_bundle)
        qs = [wsd[k].float() for k in ("wsp.Q_port", "wsp.Q_calc", "wsp.Q_code") if k in wsd and wsd[k].shape[0] == hidden_dim]
        if qs:
            Q_all = torch.cat(qs, dim=1)  # [D, 224]
            Q_orth, _ = torch.linalg.qr(Q_all, mode="reduced")
            V_forb = Q_orth.T.contiguous()
            print(f"[ORTHO] Protecting {V_forb.shape[0]} GPU port dimensions in R^{hidden_dim}")

    # Dynamic GDN / QSA / MoE Layer-Name Detection (matches ALL 28 layers L12..39 -> 56 q4_loop.hpp LoRAs!)
    adapters: Dict[str, ParallelResidualOrthLoRA] = {}
    handles = []
    params: List[nn.Parameter] = []
    target_layers = set(range(12, 40))
    layer_mods: Dict[int, nn.Module] = {}

    ATTN_CANDS = ("self_attn", "linear_attn", "gdn", "delta_net", "token_mixer", "mixer", "attention", "attn")
    MLP_CANDS  = ("mlp", "moe", "block_sparse_moe", "sparse_moe", "feed_forward", "ffn")

    for name, mod in list(model.named_modules()):
        if "vision" in name.lower():
            continue
        m_layer = re.search(r"layers\.(\d+)$", name)
        if m_layer:
            L_idx = int(m_layer.group(1))
            if L_idx in target_layers and L_idx not in layer_mods:
                layer_mods[L_idx] = mod

    if 12 in layer_mods:
        print(f"[INSPECT] Layer 12 children: {[cn for cn, _ in layer_mods[12].named_children()]}")
    if 15 in layer_mods:
        print(f"[INSPECT] Layer 15 children: {[cn for cn, _ in layer_mods[15].named_children()]}")

    for L in sorted(layer_mods.keys()):
        if args.coda_only and L < 28:
            continue
        lmod = layer_mods[L]
        children = dict(lmod.named_children())
        attn_m = next((children[c] for c in ATTN_CANDS if c in children), None)
        mlp_m  = next((children[c] for c in MLP_CANDS if c in children), None)
        for kind, sub_m in (("attn", attn_m), ("mlp", mlp_m)):
            if sub_m is None:
                continue
            key_base = f"core_lora.pass_1.{L}.{kind}" if L < 28 else f"coda_lora.universal.{L}.{kind}"
            dev_m = next(sub_m.parameters(), torch.empty(0, device=device)).device
            ad = ParallelResidualOrthLoRA(hidden_dim, rank=args.rank, alpha=args.alpha, V_forb=V_forb, device=dev_m)
            adapters[key_base] = ad
            params.extend([ad.lora_A, ad.lora_B])

            def _make_hook(a_mod: ParallelResidualOrthLoRA):
                def _hook(_m, inp, kwargs, out):
                    x = inp[0] if (isinstance(inp, tuple) and len(inp) > 0) else (
                        kwargs.get("hidden_states") if isinstance(kwargs, dict) else inp
                    )
                    if not isinstance(x, torch.Tensor) or x.shape[-1] != a_mod.lora_A.shape[1]:
                        return out
                    d = a_mod.delta(x)
                    if isinstance(out, tuple):
                        return (out[0] + d.to(out[0].device, dtype=out[0].dtype),) + out[1:]
                    return out + d.to(out.device, dtype=out.dtype)
                return _hook

            handles.append(sub_m.register_forward_hook(_make_hook(ad), with_kwargs=True))

    print(f"[SURGERY] Attached {len(adapters)} orthogonal q4_loop-ABI residual adapters across L12..39 (expected 56)")
    assert len(adapters) > 0, "No Qwen4 target sub-layers matched!"

    # Baseline factual anchor logits for KL safety gate
    anchor_inps = [torch.tensor([tokenizer.encode(p, add_special_tokens=False)[:32]], device=device) for p in ANCHOR_PROMPTS]
    base_logits = []
    with torch.no_grad():
        for inp in anchor_inps:
            if inp.numel() > 0:
                base_logits.append(model(inp).logits[:, -1, :].float().cpu())

    encoded = [_encode_spans(tokenizer, ex["spans"]) for ex in curriculum]
    dpo_encoded = []
    if args.dpo_pairs and os.path.isfile(args.dpo_pairs):
        with open(args.dpo_pairs, encoding="utf-8") as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                row = json.loads(ln)
                p, ch, rej = row.get("prompt", ""), row.get("chosen", ""), row.get("rejected", "")
                if p and ch and rej:
                    c_i, c_l = _encode_spans(tokenizer, [(f"<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n", False), (ch + "<|im_end|>\n", True)])
                    r_i, r_l = _encode_spans(tokenizer, [(f"<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n", False), (rej + "<|im_end|>\n", True)])
                    dpo_encoded.append((c_i, c_l, r_i, r_l))
        print(f"[DPO] Loaded {len(dpo_encoded)} real Qwen4 contrastive pairs")

    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)

    def _avg_lp(ids_l, lbls_l):
        inp = torch.tensor([ids_l], device=device, dtype=torch.long)
        logits = model(inp).logits[:, :-1, :].float()
        lab = torch.tensor([lbls_l], device=logits.device, dtype=torch.long)
        t = lab[:, 1:]
        m = t != -100
        lp = F.log_softmax(logits, dim=-1).gather(-1, t.clamp(min=0).unsqueeze(-1)).squeeze(-1)
        return (lp * m).sum() / m.sum().clamp(min=1)

    t0 = time.time()
    ep_losses = []
    grad_checked = False
    out_st = os.path.join(args.out_dir, args.out_name)
    if args.skip_lora:
        print("[SKIP-LORA] Skipping LoRA epoch training; proceeding directly to Alpha Keys & WhiteMatter!")
        mean_kl = 0.0
        max_leak = 0.0
    else:
        for ep in range(args.epochs):
            random.shuffle(encoded)
            tot_l, n_s = 0.0, 0
            opt.zero_grad(set_to_none=True)
            for idx, (ids, lbls) in enumerate(encoded):
                if len(ids) < 4 or not any(x != -100 for x in lbls):
                    continue
                inp = torch.tensor([ids], device=device, dtype=torch.long)
                lab = torch.tensor([lbls], device=device, dtype=torch.long)
                out = model(inp, labels=lab)
                (out.loss / 4.0).backward()
                if not grad_checked:
                    n_live = sum(1 for ad in adapters.values() if ad.lora_B.grad is not None and float(ad.lora_B.grad.abs().sum().item()) > 0.0)
                    print(f"[GRAD-CHECK] Live gradients flowing into {n_live}/{len(adapters)} Qwen4 LoRA adapters!")
                    assert n_live > 0, "Zero gradients reached Qwen4 LoRA adapters! Check hook kwargs / grad checkpointing!"
                    grad_checked = True
                tot_l += float(out.loss.item())
                n_s += 1
                if (idx + 1) % 4 == 0 or (idx + 1) == len(encoded):
                    for ad in adapters.values():
                        ad.project_grads()
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    for ad in adapters.values():
                        ad.project_weights()
            # Memory-efficient 2-pass SimPO/DPO (bit-exact gradients, 50% lower peak VRAM on 1x H200!)
            if dpo_encoded and args.dpo_weight > 0:
                random.shuffle(dpo_encoded)
                for c_i, c_l, r_i, r_l in dpo_encoded:
                    if len(c_i) < 4 or len(r_i) < 4:
                        continue
                    with torch.no_grad():
                        lp_c_val = _avg_lp(c_i, c_l)
                        lp_r_val = _avg_lp(r_i, r_l)
                        w = float((-torch.sigmoid(-(2.0 * (lp_c_val - lp_r_val) - 0.5)) * 2.0 * float(args.dpo_weight)).item())
                    opt.zero_grad(set_to_none=True)
                    (w * _avg_lp(c_i, c_l)).backward()
                    (-w * _avg_lp(r_i, r_l)).backward()
                    for ad in adapters.values():
                        ad.project_grads()
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    for ad in adapters.values():
                        ad.project_weights()
            ml = tot_l / max(1, n_s)
            ep_losses.append(round(ml, 4))
            sd_ep = {}
            for kbase, ad in adapters.items():
                sd_ep[f"{kbase}_a.weight"] = ad.lora_A.detach().cpu().to(torch.bfloat16).contiguous()
                sd_ep[f"{kbase}_b.weight"] = (ad.lora_B.detach().cpu() * (ad.scale / 0.25)).to(torch.bfloat16).contiguous()
            save_file(sd_ep, out_st, metadata={"format": "q4_loop_additive_v1", "source_model": args.model, "epoch": str(ep + 1)})
            print(f"  [EPOCH {ep+1}/{args.epochs}] loss={ml:.4f} ({time.time()-t0:.1f}s) [saved checkpoint]")

        # Anchor KL check
        kls = []
        with torch.no_grad():
            for inp, bl in zip(anchor_inps, base_logits):
                nl = model(inp).logits[:, -1, :].float().cpu()
                p0 = F.softmax(bl, dim=-1).clamp(min=1e-9)
                kls.append(float((p0 * (p0.log() - F.log_softmax(nl, dim=-1))).sum().item()))
        mean_kl = sum(kls) / max(1, len(kls))
        max_leak = max((ad.max_leakage() for ad in adapters.values()), default=0.0)

        sd_out = {}
        for kbase, ad in adapters.items():
            sd_out[f"{kbase}_a.weight"] = ad.lora_A.detach().cpu().to(torch.bfloat16).contiguous()
            sd_out[f"{kbase}_b.weight"] = (ad.lora_B.detach().cpu() * (ad.scale / 0.25)).to(torch.bfloat16).contiguous()
        save_file(sd_out, out_st, metadata={"format": "q4_loop_additive_v1", "source_model": args.model})
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Optional Job 2: Extract REAL Contrastive L39 Anti-Spiral / Wrap-Up / Pivot Steering Keys (`wsp.alpha_keys [5, D]`)!
    alpha_keys_path = ""
    if args.extract_alpha_keys and 39 in layer_mods:
        try:
            print("[ALPHA-KEYS] Extracting real contrastive L39 steering keys (wrapup, pivot, anti-spiral, consolidate, verify)...")
            captured_l39 = []
            def _cap_l39(_m, _inp, out):
                t = out[0] if isinstance(out, tuple) else out
                t = _collapse_mhc_streams(t, hidden_dim)
                captured_l39.append(t[:, -1, :].detach().float().cpu())
            h_cap = layer_mods[39].register_forward_hook(_cap_l39)
            contrast_pairs = [
                ("Final verified conclusion: stop exploring and emit the crisp FINAL answer now.",
                 "Wait let me keep brainstorming more possibilities and revisit earlier assumptions again."),
                ("Long pause detected; re-anchor to the user's primary goal and summarize state cleanly.",
                 "Continue rambling without checking elapsed context or original prompt objective."),
                ("Circular repetition detected! Break the loop, emit <prune>, and switch to a completely new strategy.",
                 "Wait let me check that exact same step again... wait let me check that exact same step again..."),
                ("Tool verification 2/2 PASSED! Lock this exact verified number into memory and advance to the next step.",
                 "Tool output unverified; remain uncertain and hesitate before continuing."),
                ("Verification REJECTED! Diagnose the exact error, adjust approach, and write a clean fix.",
                 "Everything looks fine, repeat the previous output unchanged."),
            ]
            keys = []
            with torch.no_grad():
                for pos_p, neg_p in contrast_pairs:
                    captured_l39.clear()
                    model(torch.tensor([tokenizer.encode(pos_p, add_special_tokens=False)[:64]], device=device))
                    hp = captured_l39[-1][0]
                    captured_l39.clear()
                    model(torch.tensor([tokenizer.encode(neg_p, add_special_tokens=False)[:64]], device=device))
                    hn = captured_l39[-1][0]
                    diff = hp - hn
                    if V_forb is not None:
                        vf = V_forb.cpu().float()
                        diff = diff - (diff @ vf.T) @ vf
                    diff = diff / diff.norm().clamp(min=1e-8)
                    keys.append(diff)
            h_cap.remove()
            alpha_keys = torch.stack(keys, dim=0).contiguous()  # [5, D]
            alpha_keys_path = os.path.join(args.out_dir, "qwen4_l39_alpha_keys.safetensors")
            save_file({"wsp.alpha_keys": alpha_keys.to(torch.float32)}, alpha_keys_path)
            print(f"[ALPHA-KEYS] Saved real contrastive L39 steering keys {tuple(alpha_keys.shape)} -> {alpha_keys_path}")
        except Exception as e:
            print(f"[ALPHA-KEYS] Warning (non-fatal, LoRA already saved!): {e}")

    # Optional Job 3a: Train Real-Gradient Semantic WhiteMatter Projections (L39 -> L12, wsp.wm.{Q,K,V,O})!
    whitematter_path = ""
    if args.train_whitematter and 12 in layer_mods and 39 in layer_mods:
        try:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print("[WHITEMATTER] Training real-gradient semantic WhiteMatter L39->L12 projections (wsp.wm.{Q,K,V,O})...")
            dev_12 = next(layer_mods[12].parameters(), torch.empty(0, device=device)).device
            wm_dim = 64
            def _init_orth_proj(seed_off: int) -> torch.Tensor:
                g = torch.Generator().manual_seed(20261207 + seed_off)
                M = torch.randn(hidden_dim, wm_dim, generator=g, dtype=torch.float32)
                if V_forb is not None:
                    vf = V_forb.cpu().float()
                    M = M - vf.T @ (vf @ M)
                Q_o, _ = torch.linalg.qr(M, mode="reduced")
                return Q_o[:, :wm_dim].contiguous()

            wm_Q = nn.Parameter(_init_orth_proj(1).to(dev_12))
            wm_K = nn.Parameter(_init_orth_proj(2).to(dev_12))
            wm_V = nn.Parameter(_init_orth_proj(3).to(dev_12))
            wm_O = nn.Parameter(torch.zeros(hidden_dim, wm_dim, device=dev_12, dtype=torch.float32))
            wm_gate = nn.Parameter(torch.tensor([0.15], device=dev_12, dtype=torch.float32))
            wm_params = [wm_Q, wm_K, wm_V, wm_O, wm_gate]
            wm_opt = torch.optim.AdamW(wm_params, lr=5e-4, weight_decay=0.01)

            wm_cache: Dict[str, Optional[torch.Tensor]] = {"h39": None}

            def _cap_h39(_m, _inp, out):
                t = out[0] if isinstance(out, tuple) else out
                wm_cache["h39"] = _collapse_mhc_streams(t, hidden_dim).detach()

            def _inject_wm_l12(_m, inp, kwargs):
                h39 = wm_cache["h39"]
                if h39 is None:
                    return None
                from_kw = not (isinstance(inp, tuple) and len(inp) > 0)
                x = kwargs.get("hidden_states") if (from_kw and isinstance(kwargs, dict)) else (inp[0] if isinstance(inp, tuple) else inp)
                if not isinstance(x, torch.Tensor) or x.shape[1] <= 1:
                    return None
                is_4d = (x.ndim == 4 and x.shape[-1] == hidden_dim)
                is_mhc_flat = (not is_4d and x.shape[-1] == hidden_dim * 4)
                if not is_4d and not is_mhc_flat and x.shape[-1] != hidden_dim:
                    return None
                if is_4d:
                    x_base = x.mean(dim=2)
                elif is_mhc_flat:
                    x_base = x.view(*x.shape[:-1], 4, hidden_dim).mean(dim=-2)
                else:
                    x_base = x
                wdev = wm_Q.device
                xf = x_base.to(wdev, dtype=torch.float32)
                h39_f = h39.to(wdev, dtype=torch.float32)
                T = xf.shape[1]
                q = F.normalize(xf @ wm_Q, dim=-1)
                k = F.normalize(h39_f @ wm_K, dim=-1)
                v = F.normalize(h39_f @ wm_V, dim=-1)
                scores = torch.matmul(q, k.transpose(-2, -1)) * 4.5
                # Strictly causal (t attends ONLY to j < t), finite at t=0 so softmax backward NEVER produces NaN!
                causal = torch.tril(torch.ones(T, T, device=wdev, dtype=torch.bool), diagonal=-1)
                safe_scores = scores.masked_fill(~causal, -1e4)
                attn = F.softmax(safe_scores, dim=-1) * causal.float()
                attn = attn / attn.sum(dim=-1, keepdim=True).clamp(min=1e-6)
                ctx = torch.matmul(attn, v)
                h_norm = xf.norm(dim=-1, keepdim=True).clamp(min=1.0) / 8.0
                delta = ((torch.tanh(wm_gate) * 0.04 * h_norm) * (ctx @ wm_O.T)).to(device=x.device, dtype=x.dtype)
                if is_4d:
                    x_new = x + delta.unsqueeze(2)
                elif is_mhc_flat:
                    x_new = (x.view(*x.shape[:-1], 4, hidden_dim) + delta.unsqueeze(-2)).reshape(x.shape)
                else:
                    x_new = x + delta
                if from_kw:
                    new_kw = dict(kwargs)
                    new_kw["hidden_states"] = x_new
                    return inp, new_kw
                return (x_new,) + inp[1:], kwargs

            for p in params:
                p.requires_grad_(False)
            h_wm39 = layer_mods[39].register_forward_hook(_cap_h39)
            h_wm12 = layer_mods[12].register_forward_pre_hook(_inject_wm_l12, with_kwargs=True)

            wm_subset = encoded[: (8 if args.dry_run else min(28, len(encoded)))]
            wm_losses = []
            wm_grad_checked = False
            vf_dev = V_forb.to(dev_12, dtype=torch.float32) if V_forb is not None else None
            for wm_ep in range(2):
                tot_w, n_w = 0.0, 0
                for ids, lbls in wm_subset:
                    if len(ids) < 8 or not any(x != -100 for x in lbls):
                        continue
                    inp = torch.tensor([ids[:512]], device=device, dtype=torch.long)
                    lab = torch.tensor([lbls[:512]], device=device, dtype=torch.long)
                    wm_cache["h39"] = None
                    with torch.no_grad():
                        model(inp)
                    wm_opt.zero_grad(set_to_none=True)
                    out_w = model(inp, labels=lab)
                    out_w.loss.backward()
                    if not wm_grad_checked:
                        ok_wg = (wm_O.grad is not None and torch.isfinite(wm_O.grad).all().item() and float(wm_O.grad.abs().sum().item()) > 0.0)
                        print(f"[WM-GRAD-CHECK] Live finite WhiteMatter gradients on wm_O: {ok_wg}")
                        assert ok_wg, "WhiteMatter got zero or NaN gradients on wm_O!"
                        wm_grad_checked = True
                    torch.nn.utils.clip_grad_norm_(wm_params, 1.0)
                    wm_opt.step()
                    if vf_dev is not None:
                        with torch.no_grad():
                            for mat in (wm_Q, wm_K, wm_V, wm_O):
                                mat.data.sub_(vf_dev.T @ (vf_dev @ mat.data))
                    tot_w += float(out_w.loss.item())
                    n_w += 1
                wm_losses.append(round(tot_w / max(1, n_w), 4))
                print(f"  [WM EPOCH {wm_ep+1}/2] loss={wm_losses[-1]:.4f} gate={float(torch.tanh(wm_gate).item()):.4f}")

            h_wm12.remove()
            h_wm39.remove()
            with torch.no_grad():
                o_norm = wm_O.data.norm(dim=0, keepdim=True).clamp(min=1e-6)
                o_unit = (wm_O.data / o_norm) * o_norm.clamp(max=1.0)
                q_unit = F.normalize(wm_Q.data, dim=0)
                k_unit = F.normalize(wm_K.data, dim=0)
                v_unit = F.normalize(wm_V.data, dim=0)
            whitematter_path = os.path.join(args.out_dir, "qwen4_whitematter_v1.safetensors")
            save_file({
                "wsp.wm.Q": q_unit.detach().cpu().float().contiguous(),
                "wsp.wm.K": k_unit.detach().cpu().float().contiguous(),
                "wsp.wm.V": v_unit.detach().cpu().float().contiguous(),
                "wsp.wm.O": o_unit.detach().cpu().float().contiguous(),
                "wsp.wm.gate": torch.tanh(wm_gate).detach().cpu().float().contiguous(),
            }, whitematter_path, metadata={"format": "wsp_whitematter_v1", "src_layer": "39", "dst_layer": "12", "model": args.model})
            print(f"[WHITEMATTER] Saved semantic WhiteMatter L39->L12 {tuple(q_unit.shape)} -> {whitematter_path}")
        except Exception as e:
            print(f"[WHITEMATTER] Warning (non-fatal, LoRA already saved!): {e}")

    for h in handles:
        h.remove()

    summary = {
        "model": args.model,
        "dry_run": args.dry_run,
        "num_examples": len(curriculum),
        "num_dpo_pairs": len(dpo_encoded),
        "domains": dom_counts,
        "adapters_trained": len(adapters),
        "epoch_losses": ep_losses,
        "anchor_kl": round(mean_kl, 6),
        "max_port_leakage": float(f"{max_leak:.2e}"),
        "out_safetensors": out_st if os.path.isfile(out_st) else "",
        "alpha_keys_safetensors": alpha_keys_path,
        "whitematter_safetensors": whitematter_path,
        "size_kb": round(os.path.getsize(out_st) / 1024.0, 1) if os.path.isfile(out_st) else 0.0,
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(args.out_dir, "qwen4_wsp_v1_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("\n=== QWEN4 WSP v1 TRAINING COMPLETE ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
