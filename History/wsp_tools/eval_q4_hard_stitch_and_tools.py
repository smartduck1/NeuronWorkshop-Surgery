#!/usr/bin/env python3
"""Next-Level 6-Probe Hard Multi-File Stitching + Self-Timer & Tool-Use Benchmark (`eval_q4_hard_stitch_and_tools.py`).

Pushes Qwen4-35B-A3B AND Inkling-2-Mini much harder than our 8/8 baseline suite:
  Part A — Heavy 5-6 File Repo Refactors & Cross-Module Stitching (3 probes):
    1. HARD1_6file_ecommerce_refactor    — 6-file package (`shop/*`), edit 3 coupled files (`inventory.py`,
                                           `pricing.py`, `checkout.py`) with atomic rollback, Decimal coupons+tax, idempotency.
    2. HARD2_5file_event_bus_stitch      — 5-file package (`bus/*`), stitch wildcard router (`*`/`#`) + middleware +
                                           retry-with-DLQ runtime across `router.py` + `runtime.py`.
    3. HARD3_5file_dag_pipeline_stitch   — 5-file package (`pipe/*`), cycle-safe DAG registry + topological runner
                                           with fallback recovery & immutability across `registry.py` + `runner.py`.

  Part B — Live Self-Timers, Timed Self-Actions, Multi-Level Stages & Multi-File `<check>` (3 probes):
    4. TOOL1_staged_self_timer_workflow  — Multi-level `<stages>` + `<stage>` + `<timer>` + exact loan amortization code.
    5. TOOL2_multifile_self_check_repair — 4-file broken project repaired & self-verified LIVE via `<check>` in-loop!
    6. TOOL3_autonomous_timed_action     — `<note>` + `<timer>after 2s: run:recall:ledger_rule</timer>` live firing + exact fee engine!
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
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

WSP_DIR = os.path.dirname(os.path.abspath(__file__))
Q4_LEDGER = os.path.join(WSP_DIR, "q4_surgery_ledger")
INK_LEDGER = os.path.join(WSP_DIR, "local_surgery_ledger")
if WSP_DIR not in sys.path:
    sys.path.insert(0, WSP_DIR)

from eval_q4_stitch_project import extract_project_files, stream_chat_split, verify_project_files
from local_gpu_guard import SpeedGuard, ensure_clean_gpu
from wsp_live_port import detect_thought_divergence


HARD_PROBES: List[Dict[str, Any]] = [
    # -----------------------------------------------------------------------
    # HARD 1: 6-File E-Commerce Package — Coupled 3-File Refactor!
    # -----------------------------------------------------------------------
    {
        "id": "HARD1_6file_ecommerce_refactor",
        "cat": "hard_6file",
        "target_files": ["shop/inventory.py", "shop/pricing.py", "shop/checkout.py"],
        "base_files": {
            "shop/__init__.py": "",
            "shop/errors.py": (
                "class ShopError(Exception): pass\n"
                "class OutOfStockError(ShopError): pass\n"
                "class CouponError(ShopError): pass\n"
                "class PaymentError(ShopError): pass\n"
            ),
            "shop/models.py": (
                "from dataclasses import dataclass\n"
                "from decimal import Decimal\n"
                "from typing import Dict\n\n"
                "@dataclass(frozen=True)\n"
                "class Product:\n"
                "    sku: str\n"
                "    unit_price: Decimal\n\n"
                "@dataclass(frozen=True)\n"
                "class Coupon:\n"
                "    code: str\n"
                "    kind: str  # 'percent' or 'fixed'\n"
                "    value: Decimal\n"
                "    expired: bool = False\n\n"
                "@dataclass(frozen=True)\n"
                "class Order:\n"
                "    order_id: str\n"
                "    items: Dict[str, int]\n"
                "    subtotal: Decimal\n"
                "    discount: Decimal\n"
                "    tax: Decimal\n"
                "    total: Decimal\n"
            ),
            "shop/coupons.py": (
                "from typing import Dict, Optional\n"
                "from shop.models import Coupon\n\n"
                "class CouponRegistry:\n"
                "    def __init__(self):\n"
                "        self._map: Dict[str, Coupon] = {}\n"
                "    def register(self, c: Coupon) -> None:\n"
                "        self._map[c.code.upper()] = c\n"
                "    def get(self, code: str) -> Optional[Coupon]:\n"
                "        return self._map.get(code.upper())\n"
            ),
        },
        "prompt": (
            "Refactor & stitch 3 coupled modules (`shop/inventory.py`, `shop/pricing.py`, `shop/checkout.py`) in an existing 6-file Python package.\n\n"
            "UNTOUCHED `shop/errors.py`: `ShopError`, `OutOfStockError`, `CouponError`, `PaymentError`.\n"
            "UNTOUCHED `shop/models.py`:\n"
            "```python\n"
            "@dataclass(frozen=True)\nclass Product:\n    sku: str\n    unit_price: Decimal\n"
            "@dataclass(frozen=True)\nclass Coupon:\n    code: str\n    kind: str  # 'percent' or 'fixed'\n    value: Decimal\n    expired: bool = False\n"
            "@dataclass(frozen=True)\nclass Order:\n    order_id: str; items: Dict[str, int]; subtotal: Decimal; discount: Decimal; tax: Decimal; total: Decimal\n"
            "```\n"
            "UNTOUCHED `shop/coupons.py`: `CouponRegistry` with `.register(c)` and `.get(code) -> Optional[Coupon]`.\n\n"
            "Implement ALL 3 target files cleanly:\n"
            "1. `# FILE: shop/inventory.py` — `class Inventory`:\n"
            "   - `__init__(self, initial_stock: Dict[str, int])` (copy dict), `available(self, sku: str) -> int`.\n"
            "   - `reserve(self, sku: str, qty: int) -> None`: if `qty <= 0` raise `ValueError`; if `available(sku) < qty` raise `OutOfStockError`; move `qty` from available into reserved.\n"
            "   - `release(self, sku: str, qty: int) -> None`: return `qty` from reserved back to available (raise `ValueError` if `qty <= 0` or `qty > reserved`).\n"
            "   - `commit_reservation(self, sku: str, qty: int) -> None`: finalize `qty` out of reserved (raise `ValueError` if `qty <= 0` or `qty > reserved`).\n"
            "2. `# FILE: shop/pricing.py` — `def price_cart(items: Dict[str, int], products: Dict[str, Product], coupon_codes: List[str], coupons: CouponRegistry, tax_rate: Decimal) -> Tuple[Decimal, Decimal, Decimal, Decimal]`:\n"
            "   - Returns `(subtotal, discount, tax, total)` all `Decimal` quantized to `'0.01'` (`ROUND_HALF_UP`).\n"
            "   - Compute `subtotal = sum(products[sku].unit_price * qty)` (raise `KeyError` if unknown sku, `ValueError` if `qty <= 0`).\n"
            "   - Lookup every code in `coupon_codes`: raise `CouponError` if unknown, expired, or duplicate code (case-insensitive).\n"
            "   - Apply ALL `'percent'` coupons FIRST (sequentially or summed percentage? Apply sequentially on running price: `running = running * (Decimal(1) - c.value / Decimal(100))`), then ALL `'fixed'` coupons (`running = running - c.value`), flooring `running` at `Decimal('0.00')`.\n"
            "   - Quantize `discounted = running.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)`, `discount = (subtotal - discounted).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)`, `tax = (discounted * tax_rate).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)`, `total = (discounted + tax).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)`.\n"
            "3. `# FILE: shop/checkout.py` — `class CheckoutService`:\n"
            "   - `__init__(self, inventory: Inventory, products: Dict[str, Product], coupons: CouponRegistry, payment_fn, tax_rate: Decimal = Decimal('0.00'))` where `payment_fn(order_id: str, amount: Decimal)` raises `PaymentError` on failure.\n"
            "   - `place_order(self, order_id: str, items: Dict[str, int], coupon_codes: Optional[List[str]] = None) -> Order`:\n"
            "     - Idempotent: if `order_id` already succeeded, return the exact cached `Order` immediately WITHOUT calling `payment_fn` or modifying inventory!\n"
            "     - Validate & price FIRST via `price_cart`.\n"
            "     - Reserve items atomically: if reserving a later item raises `OutOfStockError`, `release()` all already-reserved items in this order before re-raising!\n"
            "     - Call `payment_fn(order_id, total)`: if it raises ANY exception (e.g. `PaymentError`), `release()` all reserved items before re-raising!\n"
            "     - On payment success, `commit_reservation()` for all items, cache & return `Order`.\n\n"
            "Output ALL 3 complete files as fenced Python blocks labeled `# FILE: shop/inventory.py`, `# FILE: shop/pricing.py`, and `# FILE: shop/checkout.py`."
        ),
        "regression_tests": (
            "from decimal import Decimal\n"
            "from shop.models import Product, Coupon\n"
            "from shop.coupons import CouponRegistry\n"
            "from shop.inventory import Inventory\n"
            "from shop.checkout import CheckoutService\n"
            "inv = Inventory({'A': 5, 'B': 2})\n"
            "prods = {'A': Product('A', Decimal('20.00')), 'B': Product('B', Decimal('50.00'))}\n"
            "creg = CouponRegistry()\n"
            "charges = []\n"
            "svc = CheckoutService(inv, prods, creg, lambda oid, amt: charges.append((oid, amt)), tax_rate=Decimal('0.10'))\n"
            "o1 = svc.place_order('ord1', {'A': 2, 'B': 1})\n"
            "assert o1.subtotal == Decimal('90.00') and o1.discount == Decimal('0.00') and o1.tax == Decimal('9.00') and o1.total == Decimal('99.00')\n"
            "assert inv.available('A') == 3 and inv.available('B') == 1 and len(charges) == 1\n"
        ),
        "feature_tests": (
            "from decimal import Decimal\n"
            "from shop.errors import OutOfStockError, CouponError, PaymentError\n"
            "from shop.models import Product, Coupon\n"
            "from shop.coupons import CouponRegistry\n"
            "from shop.inventory import Inventory\n"
            "from shop.checkout import CheckoutService\n"
            "inv = Inventory({'A': 5, 'B': 1})\n"
            "prods = {'A': Product('A', Decimal('100.00')), 'B': Product('B', Decimal('50.00'))}\n"
            "creg = CouponRegistry()\n"
            "creg.register(Coupon('P10', 'percent', Decimal('10')))\n"
            "creg.register(Coupon('F25', 'fixed', Decimal('25')))\n"
            "creg.register(Coupon('OLD', 'fixed', Decimal('5'), expired=True))\n"
            "creg.register(Coupon('HUGE', 'fixed', Decimal('500')))\n"
            "fail_next = [False]; charges = []\n"
            "def pay(oid, amt):\n"
            "    if fail_next[0]: raise PaymentError('declined')\n"
            "    charges.append((oid, amt))\n"
            "svc = CheckoutService(inv, prods, creg, pay, tax_rate=Decimal('0.08'))\n"
            "# 1. Atomic rollback on OutOfStock for second item (A must remain 5!)\n"
            "try:\n"
            "    svc.place_order('bad_stock', {'A': 2, 'B': 2}); assert False\n"
            "except OutOfStockError:\n"
            "    pass\n"
            "assert inv.available('A') == 5 and inv.available('B') == 1\n"
            "# 2. Payment failure releases ALL reservations!\n"
            "fail_next[0] = True\n"
            "try:\n"
            "    svc.place_order('bad_pay', {'A': 2, 'B': 1}); assert False\n"
            "except PaymentError:\n"
            "    pass\n"
            "assert inv.available('A') == 5 and inv.available('B') == 1 and charges == []\n"
            "fail_next[0] = False\n"
            "# 3. Percent FIRST then fixed: 100 -> -10% = 90 -> -25 = 65 -> tax 8% = 5.20 -> total 70.20\n"
            "o = svc.place_order('o_ok', {'A': 1}, coupon_codes=['F25', 'P10'])\n"
            "assert o.subtotal == Decimal('100.00') and o.discount == Decimal('35.00') and o.tax == Decimal('5.20') and o.total == Decimal('70.20'), o\n"
            "# 4. Idempotent replay returns same Order without charging or reducing stock again!\n"
            "o_rep = svc.place_order('o_ok', {'A': 1}, coupon_codes=['F25', 'P10'])\n"
            "assert o_rep == o and len(charges) == 1 and inv.available('A') == 4\n"
            "# 5. Floor at 0.00 + expired/dup coupon rejection\n"
            "o_free = svc.place_order('o_free', {'A': 1}, coupon_codes=['HUGE'])\n"
            "assert o_free.total == Decimal('0.00') and o_free.tax == Decimal('0.00')\n"
            "for bad_c in (['OLD'], ['P10', 'p10'], ['NOPE']):\n"
            "    try:\n"
            "        svc.place_order('bad_c', {'A': 1}, coupon_codes=bad_c); assert False\n"
            "    except CouponError:\n"
            "        pass\n"
        ),
    },
    # -----------------------------------------------------------------------
    # HARD 2: 5-File Event Bus — Wildcard Router + Middleware + Retry/DLQ Runtime
    # -----------------------------------------------------------------------
    {
        "id": "HARD2_5file_event_bus_stitch",
        "cat": "hard_5file",
        "target_files": ["bus/router.py", "bus/runtime.py"],
        "base_files": {
            "bus/__init__.py": "",
            "bus/types.py": (
                "from dataclasses import dataclass, field\n"
                "from typing import Any, Dict, List\n\n"
                "@dataclass\n"
                "class Event:\n"
                "    topic: str\n"
                "    payload: Dict[str, Any]\n"
                "    headers: Dict[str, Any] = field(default_factory=dict)\n\n"
                "@dataclass(frozen=True)\n"
                "class DeliveryReport:\n"
                "    delivered: List[str]\n"
                "    dead_lettered: List[str]\n"
            ),
            "bus/middleware.py": (
                "from typing import Callable, List, Tuple\n"
                "from bus.types import Event\n\n"
                "class MiddlewareChain:\n"
                "    def __init__(self):\n"
                "        self._items: List[Tuple[int, int, Callable]] = []\n"
                "        self._seq = 0\n"
                "    def use(self, fn: Callable[[Event, Callable[[Event], None]], None], priority: int = 0) -> None:\n"
                "        self._seq += 1\n"
                "        self._items.append((-priority, self._seq, fn))\n"
                "        self._items.sort()\n"
                "    def execute(self, event: Event, terminal: Callable[[Event], None]) -> None:\n"
                "        def _build(idx: int) -> Callable[[Event], None]:\n"
                "            if idx >= len(self._items):\n"
                "                return terminal\n"
                "            mw = self._items[idx][2]\n"
                "            nxt = _build(idx + 1)\n"
                "            return lambda ev: mw(ev, nxt)\n"
                "        _build(0)(event)\n"
            ),
            "bus/dead_letter.py": (
                "from dataclasses import dataclass\n"
                "from typing import List\n"
                "from bus.types import Event\n\n"
                "@dataclass(frozen=True)\n"
                "class DeadLetter:\n"
                "    event: Event\n"
                "    handler_name: str\n"
                "    error: str\n\n"
                "class DeadLetterQueue:\n"
                "    def __init__(self):\n"
                "        self.items: List[DeadLetter] = []\n"
                "    def push(self, event: Event, handler_name: str, error: str) -> None:\n"
                "        self.items.append(DeadLetter(event=event, handler_name=handler_name, error=error))\n"
            ),
        },
        "prompt": (
            "Stitch two new modules (`bus/router.py` and `bus/runtime.py`) into an existing 5-file Python event-bus project.\n\n"
            "UNTOUCHED `bus/types.py`: `Event(topic, payload, headers={})`, `DeliveryReport(delivered: List[str], dead_lettered: List[str])`.\n"
            "UNTOUCHED `bus/middleware.py`: `MiddlewareChain` with `.use(fn, priority=0)` and `.execute(event, terminal)`.\n"
            "UNTOUCHED `bus/dead_letter.py`: `DeadLetterQueue` with `.items` and `.push(event, handler_name, error)`.\n\n"
            "Implement BOTH target files:\n"
            "1. `# FILE: bus/router.py`:\n"
            "   - `def match_topic(pattern: str, topic: str) -> bool`: dot-separated AMQP topic matching where:\n"
            "     - `*` matches EXACTLY ONE non-empty segment.\n"
            "     - `#` matches ZERO OR MORE segments (e.g. `orders.#` matches `orders`, `orders.us`, `orders.us.paid`; `#` matches any topic; `a.#.z` matches `a.z` and `a.b.c.z`).\n"
            "   - `class TopicRouter`:\n"
            "     - `subscribe(self, pattern: str, name: str, handler: Callable[[Event], None], priority: int = 0) -> None`\n"
            "     - `unsubscribe(self, name: str) -> bool` (removes all subscriptions with `name`; returns True if any removed)\n"
            "     - `match(self, topic: str) -> List[Tuple[str, Callable[[Event], None]]]`: returns matching `(name, handler)` sorted by `(-priority, registration_order)`.\n"
            "2. `# FILE: bus/runtime.py` — `class EventRuntime`:\n"
            "   - `__init__(self, router: TopicRouter, middleware: Optional[MiddlewareChain] = None, dlq: Optional[DeadLetterQueue] = None, max_retries: int = 2)`\n"
            "   - `publish(self, event: Event) -> DeliveryReport`:\n"
            "     - Find all matching `(name, handler)` from `self.router.match(event.topic)`.\n"
            "     - For each handler independently: run it through `self.middleware.execute(event, handler)` (if middleware exists, else `handler(event)`).\n"
            "     - If a handler raises an exception, retry up to `self.max_retries` additional times (total attempts = `1 + max_retries`).\n"
            "     - If all attempts fail, push `(event, name, str(last_exc))` to `self.dlq` and record `name` in `dead_lettered` — NEVER abort delivery to remaining matched handlers!\n"
            "     - If an attempt succeeds, record `name` in `delivered`.\n"
            "     - Return `DeliveryReport(delivered=..., dead_lettered=...)`.\n\n"
            "Output BOTH complete files as fenced Python blocks labeled `# FILE: bus/router.py` and `# FILE: bus/runtime.py`."
        ),
        "regression_tests": (
            "from bus.types import Event\n"
            "from bus.router import TopicRouter, match_topic\n"
            "from bus.runtime import EventRuntime\n"
            "assert match_topic('orders.paid', 'orders.paid') and not match_topic('orders.paid', 'orders.new')\n"
            "r = TopicRouter(); seen = []\n"
            "r.subscribe('orders.paid', 'h1', lambda e: seen.append(e.payload['id']))\n"
            "rt = EventRuntime(r)\n"
            "rep = rt.publish(Event('orders.paid', {'id': 7}))\n"
            "assert rep.delivered == ['h1'] and rep.dead_lettered == [] and seen == [7]\n"
        ),
        "feature_tests": (
            "from bus.types import Event\n"
            "from bus.middleware import MiddlewareChain\n"
            "from bus.dead_letter import DeadLetterQueue\n"
            "from bus.router import TopicRouter, match_topic\n"
            "from bus.runtime import EventRuntime\n"
            "# Wildcard edge cases\n"
            "assert match_topic('orders.*', 'orders.us') and not match_topic('orders.*', 'orders.us.paid') and not match_topic('orders.*', 'orders')\n"
            "assert match_topic('orders.#', 'orders') and match_topic('orders.#', 'orders.us.paid') and match_topic('a.#.z', 'a.z') and match_topic('a.#.z', 'a.b.c.z')\n"
            "assert not match_topic('a.#.z', 'a.b.c')\n"
            "# Priority + middleware + retry recovery + DLQ isolation\n"
            "r = TopicRouter(); mw = MiddlewareChain(); dlq = DeadLetterQueue()\n"
            "trace = []\n"
            "def add_tag(ev, nxt):\n"
            "    ev.headers['mw'] = ev.headers.get('mw', 0) + 1\n"
            "    nxt(ev)\n"
            "mw.use(add_tag, priority=10)\n"
            "flaky_tries = [0]\n"
            "def flaky(ev):\n"
            "    flaky_tries[0] += 1\n"
            "    if flaky_tries[0] < 3: raise RuntimeError('transient')\n"
            "    trace.append(('flaky', ev.headers['mw']))\n"
            "def always_bad(ev): raise ValueError('poison')\n"
            "def good_low(ev): trace.append(('good_low', ev.topic))\n"
            "r.subscribe('orders.#', 'low', good_low, priority=1)\n"
            "r.subscribe('orders.*', 'flaky', flaky, priority=10)\n"
            "r.subscribe('orders.us', 'bad', always_bad, priority=5)\n"
            "rt = EventRuntime(r, middleware=mw, dlq=dlq, max_retries=2)\n"
            "rep = rt.publish(Event('orders.us', {'v': 1}))\n"
            "assert rep.delivered == ['flaky', 'low'] and rep.dead_lettered == ['bad'], rep\n"
            "assert len(dlq.items) == 1 and dlq.items[0].handler_name == 'bad' and 'poison' in dlq.items[0].error\n"
            "assert trace[0][0] == 'flaky' and trace[1] == ('good_low', 'orders.us')\n"
            "assert r.unsubscribe('bad') is True and r.unsubscribe('bad') is False\n"
        ),
    },
    # -----------------------------------------------------------------------
    # HARD 3: 5-File DAG Pipeline — Cycle-Safe Registry + Topological Fallback Runner
    # -----------------------------------------------------------------------
    {
        "id": "HARD3_5file_dag_pipeline_stitch",
        "cat": "hard_5file",
        "target_files": ["pipe/registry.py", "pipe/runner.py"],
        "base_files": {
            "pipe/__init__.py": "",
            "pipe/core.py": (
                "from dataclasses import dataclass\n"
                "from typing import Optional\n\n"
                "class PipelineError(RuntimeError): pass\n\n"
                "@dataclass(frozen=True)\n"
                "class StageResult:\n"
                "    name: str\n"
                "    status: str  # 'ok' or 'fallback'\n"
                "    error: Optional[str] = None\n"
            ),
            "pipe/validators.py": (
                "def require_keys(*keys):\n"
                "    def _fn(rec):\n"
                "        for k in keys:\n"
                "            if k not in rec: raise KeyError(f'missing {k}')\n"
                "        return rec\n"
                "    return _fn\n"
            ),
            "pipe/transforms.py": (
                "def scale_field(field: str, factor: float):\n"
                "    def _fn(rec):\n"
                "        out = dict(rec); out[field] = out[field] * factor; return out\n"
                "    return _fn\n"
            ),
        },
        "prompt": (
            "Implement `pipe/registry.py` and `pipe/runner.py` in a 5-file DAG processing pipeline package.\n\n"
            "UNTOUCHED `pipe/core.py`: `PipelineError(RuntimeError)`, `StageResult(name: str, status: str, error: Optional[str] = None)`.\n"
            "UNTOUCHED `pipe/validators.py` & `pipe/transforms.py`: pure stage callables `fn(record: dict) -> dict`.\n\n"
            "Implement BOTH target files:\n"
            "1. `# FILE: pipe/registry.py` — `class StageRegistry`:\n"
            "   - `register(self, name: str, fn: Callable[[dict], dict], depends_on: Optional[List[str]] = None, fallback: Optional[Callable[[dict, Exception], dict]] = None) -> None`:\n"
            "     - Reject duplicate `name` or self-dependency (`name in depends_on`) with `PipelineError`.\n"
            "   - `execution_order(self) -> List[str]`:\n"
            "     - Validate every referenced dependency exists in registry (else raise `PipelineError`).\n"
            "     - Return exact topological order with **lexicographical tie-breaking** (min-heap / smallest ready stage name first!).\n"
            "     - If a cycle exists, raise `PipelineError('cycle detected')`.\n"
            "   - `get(self, name: str)` returns stage spec object/dict containing `name`, `fn`, `depends_on`, `fallback`.\n"
            "2. `# FILE: pipe/runner.py` — `class DAGRunner`:\n"
            "   - `__init__(self, registry: StageRegistry)`\n"
            "   - `run(self, record: dict) -> Tuple[dict, List[StageResult]]`:\n"
            "     - Deep-copy `record` so caller's dict is NEVER mutated.\n"
            "     - Compute `order = self.registry.execution_order()`.\n"
            "     - Run each stage `cur = stage.fn(cur)`: if it succeeds, append `StageResult(name, 'ok')`.\n"
            "     - If `stage.fn(cur)` raises `exc`: if `stage.fallback is not None`, call `cur = stage.fallback(copy.deepcopy(cur), exc)` and append `StageResult(name, 'fallback', str(exc))`; else raise `PipelineError(f'stage {name} failed: {exc}') from exc`.\n"
            "     - Return `(cur, trace)`.\n\n"
            "Output BOTH complete files as fenced Python blocks labeled `# FILE: pipe/registry.py` and `# FILE: pipe/runner.py`."
        ),
        "regression_tests": (
            "from pipe.validators import require_keys\n"
            "from pipe.transforms import scale_field\n"
            "from pipe.registry import StageRegistry\n"
            "from pipe.runner import DAGRunner\n"
            "reg = StageRegistry()\n"
            "reg.register('b_scale', scale_field('x', 3), depends_on=['a_val'])\n"
            "reg.register('a_val', require_keys('x'))\n"
            "orig = {'x': 4}\n"
            "out, tr = DAGRunner(reg).run(orig)\n"
            "assert orig == {'x': 4} and out == {'x': 12} and [t.name for t in tr] == ['a_val', 'b_scale']\n"
        ),
        "feature_tests": (
            "from pipe.core import PipelineError\n"
            "from pipe.registry import StageRegistry\n"
            "from pipe.runner import DAGRunner\n"
            "reg = StageRegistry()\n"
            "# Lexicographical tie-breaking: d -> (b, c) -> a, plus fallback recovery!\n"
            "reg.register('z_fin', lambda r: {**r, 'log': r['log'] + ['z_fin']}, depends_on=['b_mid', 'c_mid'])\n"
            "reg.register('c_mid', lambda r: (_ for _ in ()).throw(ZeroDivisionError('div0')), depends_on=['a_init'], fallback=lambda r, e: {**r, 'log': r['log'] + ['c_fb']})\n"
            "reg.register('b_mid', lambda r: {**r, 'log': r['log'] + ['b_mid']}, depends_on=['a_init'])\n"
            "reg.register('a_init', lambda r: {**r, 'log': ['a_init']})\n"
            "out, tr = DAGRunner(reg).run({'v': 1})\n"
            "assert out['log'] == ['a_init', 'b_mid', 'c_fb', 'z_fin'], out\n"
            "assert [(t.name, t.status) for t in tr] == [('a_init', 'ok'), ('b_mid', 'ok'), ('c_mid', 'fallback'), ('z_fin', 'ok')]\n"
            "# Cycle & duplicate & missing dep detection\n"
            "r2 = StageRegistry(); r2.register('x', lambda r: r, depends_on=['y']); r2.register('y', lambda r: r, depends_on=['x'])\n"
            "try:\n"
            "    r2.execution_order(); assert False\n"
            "except PipelineError:\n"
            "    pass\n"
            "r3 = StageRegistry(); r3.register('x', lambda r: r, depends_on=['ghost'])\n"
            "try:\n"
            "    r3.execution_order(); assert False\n"
            "except PipelineError:\n"
            "    pass\n"
        ),
    },
    # -----------------------------------------------------------------------
    # TOOL 1: Multi-Level Staged Execution (`<stages>`, `<stage>`, `<timer>`) + Code + Math
    # -----------------------------------------------------------------------
    {
        "id": "TOOL1_staged_self_timer_workflow",
        "cat": "tool_stages",
        "target_files": ["amortize.py"],
        "base_files": {},
        "require_tool_patterns": [r"MULTI-LEVEL STAGES ARMED", r"STAGE PROGRESS|ALL STAGES COMPLETE"],
        "prompt": (
            "Execute this task using multi-level staged execution with your in-loop `<stages>`, `<timer>`, `<stage>`, and `<check>`/`<calc>` tools!\n"
            "Step 1: Immediately arm 3 timed stages with `<stages>L1: Math Check (20s) | L2: Build Code (35s) | L3: Verify & Emit (20s)</stages>`.\n"
            "Step 2: In L1, compute the EXACT remaining balance in cents after 3 monthly payments on a loan starting at `2400000` cents ($24,000.00), "
            "monthly interest rate `1%` (`interest_cents = (bal * 1 + 50) // 100` half-up), fixed monthly payment `213237` cents ($2,132.37): "
            "each month `bal = bal + interest_cents - payment_cents`. Mark `<stage>done L1: ...</stage>`.\n"
            "Step 3: In L2, write `amortize.py` defining `def amortize_cents(principal_cents: int, monthly_rate_bps: int, payment_cents: int, months: int) -> Tuple[int, int]:` "
            "which returns `(ending_balance_cents, total_interest_cents)` where each month `interest = (bal * monthly_rate_bps + 5000) // 10000` (if `bal <= 0` stop; if `payment_cents > bal + interest`, cap payment at `bal + interest` so balance never goes negative!). Mark `<stage>done L2: ...</stage>`.\n"
            "Step 4: In L3, verify via `<check>` (or `<test>`), close `<stage>done L3: verified</stage>`, and emit `# FILE: amortize.py` plus `FINAL_BALANCE_CENTS: <int>`."
        ),
        "regression_tests": (
            "from amortize import amortize_cents\n"
            "bal, tot_i = amortize_cents(2400000, 100, 213237, 3)\n"
            "# M1: i=24000, bal=2210763; M2: i=22108, bal=2019634; M3: i=20196, bal=1826593\n"
            "assert bal == 1826593 and tot_i == 66304, (bal, tot_i)\n"
        ),
        "feature_tests": (
            "from amortize import amortize_cents\n"
            "# Payoff clamp (never negative balance!)\n"
            "bal, tot_i = amortize_cents(10000, 100, 6000, 5)\n"
            "assert bal == 0 and tot_i == 141, (bal, tot_i)\n"
            "assert amortize_cents(5000, 0, 1000, 2) == (3000, 0)\n"
        ),
    },
    # -----------------------------------------------------------------------
    # TOOL 2: 4-File Broken Project Repaired & Self-Verified LIVE via `<check>`!
    # -----------------------------------------------------------------------
    {
        "id": "TOOL2_multifile_self_check_repair",
        "cat": "tool_check",
        "target_files": ["sched/tz.py", "sched/store.py", "sched/api.py"],
        "require_tool_patterns": [r"MULTI-FILE CHECK PASS"],
        "base_files": {
            "sched/__init__.py": "",
            "sched/models.py": (
                "from dataclasses import dataclass\n"
                "from datetime import datetime\n\n"
                "@dataclass(frozen=True)\n"
                "class Slot:\n"
                "    id: str\n"
                "    start: datetime\n"
                "    end: datetime\n"
            ),
        },
        "prompt": (
            "Debug and fix 3 cross-file bugs in this 4-file scheduling package (`sched/models.py` is UNTOUCHED), AND verify your multi-file fix LIVE in-loop using `<check># FILE: ... # TEST: ...</check>` before giving your final files!\n\n"
            "UNTOUCHED `sched/models.py`: `@dataclass(frozen=True) class Slot: id: str; start: datetime; end: datetime`.\n\n"
            "Broken `sched/tz.py` (Bug 1: naive datetimes crash when compared with aware UTC datetimes!):\n"
            "```python\n"
            "from datetime import datetime, timezone\n"
            "def to_utc(dt: datetime) -> datetime:\n"
            "    return dt.astimezone(timezone.utc)  # WRONG for naive dt or assumes local tz instead of treating naive as UTC!\n"
            "```\n"
            "Fix `to_utc(dt)`: if `dt.tzinfo is None`, attach `timezone.utc` (`dt.replace(tzinfo=timezone.utc)`); else convert `.astimezone(timezone.utc)`.\n\n"
            "Broken `sched/store.py` (Bug 2: shared mutable default list across instances!):\n"
            "```python\n"
            "class SlotStore:\n"
            "    def __init__(self, initial=[]): self._slots = initial\n"
            "    def add(self, slot): self._slots.append(slot)\n"
            "    def all(self): return self._slots\n"
            "```\n"
            "Fix `SlotStore`: safe `initial=None` copying into fresh list, `all()` returns a copy sorted by `(s.start, s.end, s.id)`.\n\n"
            "Broken `sched/api.py` (Bug 3: doesn't normalize to UTC, doesn't reject `end <= start`, doesn't detect overlaps!):\n"
            "Implement `class OverlapError(ValueError): pass` and `class Scheduler` (`__init__(self, store: SlotStore)`):\n"
            "- `book(self, slot_id: str, start: datetime, end: datetime) -> Slot`: convert `start`/`end` via `to_utc`, raise `ValueError` if `end <= start`, raise `OverlapError` if ANY existing slot overlaps (`start < s.end and s.start < end`, adjacent touching `end == s.start` is ALLOWED!), else store & return `Slot(slot_id, start_utc, end_utc)`.\n\n"
            "REQUIRED: Run `<check>` containing your fixed `sched/models.py`, `sched/tz.py`, `sched/store.py`, `sched/api.py` + `# TEST:` assertions, verify `MULTI-FILE CHECK PASS`, then emit `# FILE: sched/tz.py`, `# FILE: sched/store.py`, and `# FILE: sched/api.py`."
        ),
        "regression_tests": (
            "from datetime import datetime, timezone, timedelta\n"
            "from sched.store import SlotStore\n"
            "from sched.api import Scheduler\n"
            "s1 = SlotStore(); s2 = SlotStore()\n"
            "sch = Scheduler(s1)\n"
            "sl = sch.book('a', datetime(2026, 1, 1, 10, 0), datetime(2026, 1, 1, 11, 0))\n"
            "assert sl.start.tzinfo == timezone.utc and len(s1.all()) == 1 and len(s2.all()) == 0\n"
        ),
        "feature_tests": (
            "from datetime import datetime, timezone, timedelta\n"
            "from sched.store import SlotStore\n"
            "from sched.api import Scheduler, OverlapError\n"
            "st = SlotStore(); sch = Scheduler(st)\n"
            "tz_p2 = timezone(timedelta(hours=2))\n"
            "# Book 10:00-11:00 UTC (passed as 12:00-13:00 +02:00)\n"
            "sch.book('s1', datetime(2026, 1, 1, 12, 0, tzinfo=tz_p2), datetime(2026, 1, 1, 13, 0, tzinfo=tz_p2))\n"
            "# Adjacent 11:00-12:00 naive (treated as UTC) MUST succeed!\n"
            "sch.book('s2', datetime(2026, 1, 1, 11, 0), datetime(2026, 1, 1, 12, 0))\n"
            "# Overlapping 10:30-11:30 MUST raise OverlapError!\n"
            "try:\n"
            "    sch.book('bad', datetime(2026, 1, 1, 10, 30), datetime(2026, 1, 1, 11, 30)); assert False\n"
            "except OverlapError:\n"
            "    pass\n"
            "# Invalid end <= start MUST raise ValueError!\n"
            "try:\n"
            "    sch.book('bad2', datetime(2026, 1, 1, 14, 0), datetime(2026, 1, 1, 14, 0)); assert False\n"
            "except ValueError:\n"
            "    pass\n"
            "assert [x.id for x in st.all()] == ['s1', 's2']\n"
        ),
    },
    # -----------------------------------------------------------------------
    # TOOL 3: Autonomous Timed Self-Action (`<timer>after 2s: run:recall:...`)
    # -----------------------------------------------------------------------
    {
        "id": "TOOL3_autonomous_timed_action",
        "cat": "tool_timer",
        "target_files": ["fees.py"],
        "base_files": {},
        "require_tool_patterns": [r"TIMER ACTION ARMED", r"Timed Action Fired|TIMER STARTED"],
        "prompt": (
            "Use your autonomous in-loop timers & rolling notes to complete this task:\n"
            "1. Save the rule in L11 memory: `<note>ledger_rule: fee_bps=25, min_fee_cents=150, cap_cents=5000</note>`.\n"
            "2. Arm a fast autonomous timed self-action: `<timer>after 1s: run:recall:ledger_rule</timer>` AND start a stage timer `<timer>start build budget=25s on_expire=remind:finalize</timer>`.\n"
            "3. Implement `fees.py` containing `def calc_fee_cents(amount_cents: int) -> int:`:\n"
            "   - If `isinstance(amount_cents, bool) or not isinstance(amount_cents, int)`: raise `TypeError`.\n"
            "   - If `amount_cents <= 0`: return `0`.\n"
            "   - Compute exact integer half-up fee at `25 bps`: `raw = (amount_cents * 25 + 5000) // 10000`.\n"
            "   - Clamp to `[150, 5000]` (`max(150, min(5000, raw))`).\n"
            "4. Verify via `<check>` or `<test>`, cancel the `build` timer (`<timer>cancel build</timer>`), and output `# FILE: fees.py`."
        ),
        "regression_tests": (
            "from fees import calc_fee_cents\n"
            "assert calc_fee_cents(0) == 0 and calc_fee_cents(-500) == 0\n"
            "assert calc_fee_cents(10000) == 150  # 25 < min 150\n"
            "assert calc_fee_cents(100000) == 250  # exact 25 bps\n"
            "assert calc_fee_cents(5000000) == 5000  # capped at 5000\n"
        ),
        "feature_tests": (
            "from fees import calc_fee_cents\n"
            "# Half-up boundary: 60200 * 25 = 1505000 -> 150.5 -> 151!\n"
            "assert calc_fee_cents(60200) == 151\n"
            "assert calc_fee_cents(60199) == 150\n"
            "for bad in (True, False, 12.5, '100'):\n"
            "    try:\n"
            "        calc_fee_cents(bad); assert False\n"
            "    except TypeError:\n"
            "        pass\n"
        ),
    },
]


def run_self_test() -> bool:
    refs = {
        "HARD1_6file_ecommerce_refactor": {
            "shop/inventory.py": (
                "from typing import Dict\nfrom shop.errors import OutOfStockError\n\n"
                "class Inventory:\n"
                "    def __init__(self, initial_stock: Dict[str, int]):\n"
                "        self._avail = dict(initial_stock)\n"
                "        self._res: Dict[str, int] = {}\n"
                "    def available(self, sku: str) -> int: return self._avail.get(sku, 0)\n"
                "    def reserve(self, sku: str, qty: int) -> None:\n"
                "        if qty <= 0: raise ValueError('qty <= 0')\n"
                "        if self.available(sku) < qty: raise OutOfStockError(sku)\n"
                "        self._avail[sku] = self.available(sku) - qty\n"
                "        self._res[sku] = self._res.get(sku, 0) + qty\n"
                "    def release(self, sku: str, qty: int) -> None:\n"
                "        if qty <= 0 or self._res.get(sku, 0) < qty: raise ValueError('bad release')\n"
                "        self._res[sku] -= qty\n"
                "        self._avail[sku] = self.available(sku) + qty\n"
                "    def commit_reservation(self, sku: str, qty: int) -> None:\n"
                "        if qty <= 0 or self._res.get(sku, 0) < qty: raise ValueError('bad commit')\n"
                "        self._res[sku] -= qty\n"
            ),
            "shop/pricing.py": (
                "from decimal import Decimal, ROUND_HALF_UP\nfrom typing import Dict, List, Tuple\n"
                "from shop.errors import CouponError\nfrom shop.models import Product\nfrom shop.coupons import CouponRegistry\n\n"
                "Q = Decimal('0.01')\n"
                "def _q(x: Decimal) -> Decimal: return x.quantize(Q, rounding=ROUND_HALF_UP)\n\n"
                "def price_cart(items: Dict[str, int], products: Dict[str, Product], coupon_codes: List[str], coupons: CouponRegistry, tax_rate: Decimal) -> Tuple[Decimal, Decimal, Decimal, Decimal]:\n"
                "    sub = Decimal('0.00')\n"
                "    for sku, qty in items.items():\n"
                "        if qty <= 0: raise ValueError('qty <= 0')\n"
                "        if sku not in products: raise KeyError(sku)\n"
                "        sub += products[sku].unit_price * qty\n"
                "    sub = _q(sub)\n"
                "    seen = set(); pct = []; fix = []\n"
                "    for code in coupon_codes:\n"
                "        cu = code.upper()\n"
                "        if cu in seen: raise CouponError('dup')\n"
                "        seen.add(cu)\n"
                "        c = coupons.get(code)\n"
                "        if c is None or c.expired: raise CouponError(code)\n"
                "        (pct if c.kind == 'percent' else fix).append(c)\n"
                "    run = sub\n"
                "    for c in pct: run = run * (Decimal('1') - c.value / Decimal('100'))\n"
                "    for c in fix: run = run - c.value\n"
                "    if run < Decimal('0.00'): run = Decimal('0.00')\n"
                "    disc_price = _q(run)\n"
                "    discount = _q(sub - disc_price)\n"
                "    tax = _q(disc_price * tax_rate)\n"
                "    total = _q(disc_price + tax)\n"
                "    return sub, discount, tax, total\n"
            ),
            "shop/checkout.py": (
                "from decimal import Decimal\nfrom typing import Dict, List, Optional\n"
                "from shop.inventory import Inventory\nfrom shop.models import Order, Product\n"
                "from shop.coupons import CouponRegistry\nfrom shop.pricing import price_cart\n\n"
                "class CheckoutService:\n"
                "    def __init__(self, inventory: Inventory, products: Dict[str, Product], coupons: CouponRegistry, payment_fn, tax_rate: Decimal = Decimal('0.00')):\n"
                "        self.inventory = inventory; self.products = products; self.coupons = coupons\n"
                "        self.payment_fn = payment_fn; self.tax_rate = tax_rate; self._orders: Dict[str, Order] = {}\n"
                "    def place_order(self, order_id: str, items: Dict[str, int], coupon_codes: Optional[List[str]] = None) -> Order:\n"
                "        if order_id in self._orders: return self._orders[order_id]\n"
                "        sub, disc, tax, total = price_cart(items, self.products, list(coupon_codes or []), self.coupons, self.tax_rate)\n"
                "        reserved = []\n"
                "        try:\n"
                "            for sku, qty in items.items():\n"
                "                self.inventory.reserve(sku, qty)\n"
                "                reserved.append((sku, qty))\n"
                "            self.payment_fn(order_id, total)\n"
                "        except Exception:\n"
                "            for sku, qty in reversed(reserved): self.inventory.release(sku, qty)\n"
                "            raise\n"
                "        for sku, qty in reserved: self.inventory.commit_reservation(sku, qty)\n"
                "        order = Order(order_id=order_id, items=dict(items), subtotal=sub, discount=disc, tax=tax, total=total)\n"
                "        self._orders[order_id] = order\n"
                "        return order\n"
            ),
        },
        "HARD2_5file_event_bus_stitch": {
            "bus/router.py": (
                "from functools import lru_cache\nfrom typing import Callable, List, Tuple\nfrom bus.types import Event\n\n"
                "def match_topic(pattern: str, topic: str) -> bool:\n"
                "    p = pattern.split('.') if pattern else []\n"
                "    t = topic.split('.') if topic else []\n"
                "    @lru_cache(None)\n"
                "    def dp(i: int, j: int) -> bool:\n"
                "        if i == len(p) and j == len(t): return True\n"
                "        if i == len(p): return False\n"
                "        if p[i] == '#':\n"
                "            return dp(i + 1, j) or (j < len(t) and dp(i, j + 1))\n"
                "        if j == len(t): return False\n"
                "        return (p[i] == '*' or p[i] == t[j]) and dp(i + 1, j + 1)\n"
                "    return dp(0, 0)\n\n"
                "class TopicRouter:\n"
                "    def __init__(self):\n"
                "        self._subs = []; self._seq = 0\n"
                "    def subscribe(self, pattern: str, name: str, handler: Callable[[Event], None], priority: int = 0) -> None:\n"
                "        self._seq += 1; self._subs.append((-priority, self._seq, pattern, name, handler))\n"
                "    def unsubscribe(self, name: str) -> bool:\n"
                "        before = len(self._subs); self._subs = [s for s in self._subs if s[3] != name]\n"
                "        return len(self._subs) < before\n"
                "    def match(self, topic: str) -> List[Tuple[str, Callable[[Event], None]]]:\n"
                "        hits = [s for s in self._subs if match_topic(s[2], topic)]\n"
                "        hits.sort(key=lambda s: (s[0], s[1]))\n"
                "        return [(s[3], s[4]) for s in hits]\n"
            ),
            "bus/runtime.py": (
                "from typing import Optional\nfrom bus.types import Event, DeliveryReport\n"
                "from bus.router import TopicRouter\nfrom bus.middleware import MiddlewareChain\nfrom bus.dead_letter import DeadLetterQueue\n\n"
                "class EventRuntime:\n"
                "    def __init__(self, router: TopicRouter, middleware: Optional[MiddlewareChain] = None, dlq: Optional[DeadLetterQueue] = None, max_retries: int = 2):\n"
                "        self.router = router; self.middleware = middleware; self.dlq = dlq or DeadLetterQueue(); self.max_retries = max_retries\n"
                "    def publish(self, event: Event) -> DeliveryReport:\n"
                "        delivered, dead = [], []\n"
                "        for name, handler in self.router.match(event.topic):\n"
                "            last_exc = None; ok = False\n"
                "            for _ in range(1 + self.max_retries):\n"
                "                try:\n"
                "                    if self.middleware is not None: self.middleware.execute(event, handler)\n"
                "                    else: handler(event)\n"
                "                    ok = True; break\n"
                "                except Exception as exc:\n"
                "                    last_exc = exc\n"
                "            if ok: delivered.append(name)\n"
                "            else: self.dlq.push(event, name, str(last_exc)); dead.append(name)\n"
                "        return DeliveryReport(delivered=delivered, dead_lettered=dead)\n"
            ),
        },
        "HARD3_5file_dag_pipeline_stitch": {
            "pipe/registry.py": (
                "import heapq\nfrom dataclasses import dataclass\nfrom typing import Callable, Dict, List, Optional\nfrom pipe.core import PipelineError\n\n"
                "@dataclass\nclass StageSpec:\n    name: str; fn: Callable; depends_on: List[str]; fallback: Optional[Callable] = None\n\n"
                "class StageRegistry:\n"
                "    def __init__(self): self._stages: Dict[str, StageSpec] = {}\n"
                "    def register(self, name: str, fn: Callable, depends_on: Optional[List[str]] = None, fallback: Optional[Callable] = None) -> None:\n"
                "        deps = list(depends_on or [])\n"
                "        if name in self._stages: raise PipelineError(f'dup {name}')\n"
                "        if name in deps: raise PipelineError(f'self dep {name}')\n"
                "        self._stages[name] = StageSpec(name, fn, deps, fallback)\n"
                "    def get(self, name: str) -> StageSpec: return self._stages[name]\n"
                "    def execution_order(self) -> List[str]:\n"
                "        indeg = {k: 0 for k in self._stages}; adj: Dict[str, List[str]] = {k: [] for k in self._stages}\n"
                "        for name, sp in self._stages.items():\n"
                "            for d in sp.depends_on:\n"
                "                if d not in self._stages: raise PipelineError(f'missing dep {d}')\n"
                "                adj[d].append(name); indeg[name] += 1\n"
                "        h = [k for k, v in indeg.items() if v == 0]; heapq.heapify(h); out = []\n"
                "        while h:\n"
                "            u = heapq.heappop(h); out.append(u)\n"
                "            for nxt in adj[u]:\n"
                "                indeg[nxt] -= 1\n"
                "                if indeg[nxt] == 0: heapq.heappush(h, nxt)\n"
                "        if len(out) != len(self._stages): raise PipelineError('cycle detected')\n"
                "        return out\n"
            ),
            "pipe/runner.py": (
                "import copy\nfrom typing import List, Tuple\nfrom pipe.core import PipelineError, StageResult\nfrom pipe.registry import StageRegistry\n\n"
                "class DAGRunner:\n"
                "    def __init__(self, registry: StageRegistry): self.registry = registry\n"
                "    def run(self, record: dict) -> Tuple[dict, List[StageResult]]:\n"
                "        cur = copy.deepcopy(record); trace: List[StageResult] = []\n"
                "        for name in self.registry.execution_order():\n"
                "            sp = self.registry.get(name)\n"
                "            try:\n"
                "                cur = sp.fn(cur); trace.append(StageResult(name, 'ok'))\n"
                "            except Exception as exc:\n"
                "                if sp.fallback is not None:\n"
                "                    cur = sp.fallback(copy.deepcopy(cur), exc); trace.append(StageResult(name, 'fallback', str(exc)))\n"
                "                else:\n"
                "                    raise PipelineError(f'stage {name} failed: {exc}') from exc\n"
                "        return cur, trace\n"
            ),
        },
        "TOOL1_staged_self_timer_workflow": {
            "amortize.py": (
                "from typing import Tuple\n"
                "def amortize_cents(principal_cents: int, monthly_rate_bps: int, payment_cents: int, months: int) -> Tuple[int, int]:\n"
                "    bal = int(principal_cents); tot_i = 0\n"
                "    for _ in range(months):\n"
                "        if bal <= 0: break\n"
                "        interest = (bal * monthly_rate_bps + 5000) // 10000\n"
                "        tot_i += interest\n"
                "        pay = min(payment_cents, bal + interest)\n"
                "        bal = bal + interest - pay\n"
                "    return bal, tot_i\n"
            ),
        },
        "TOOL2_multifile_self_check_repair": {
            "sched/tz.py": (
                "from datetime import datetime, timezone\n"
                "def to_utc(dt: datetime) -> datetime:\n"
                "    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)\n"
            ),
            "sched/store.py": (
                "from typing import List, Optional\nfrom sched.models import Slot\n"
                "class SlotStore:\n"
                "    def __init__(self, initial: Optional[List[Slot]] = None): self._slots = list(initial or [])\n"
                "    def add(self, slot: Slot) -> None: self._slots.append(slot)\n"
                "    def all(self) -> List[Slot]: return sorted(self._slots, key=lambda s: (s.start, s.end, s.id))\n"
            ),
            "sched/api.py": (
                "from datetime import datetime\nfrom sched.models import Slot\nfrom sched.store import SlotStore\nfrom sched.tz import to_utc\n"
                "class OverlapError(ValueError): pass\n"
                "class Scheduler:\n"
                "    def __init__(self, store: SlotStore): self.store = store\n"
                "    def book(self, slot_id: str, start: datetime, end: datetime) -> Slot:\n"
                "        s, e = to_utc(start), to_utc(end)\n"
                "        if e <= s: raise ValueError('end <= start')\n"
                "        for cur in self.store.all():\n"
                "            if s < cur.end and cur.start < e: raise OverlapError(cur.id)\n"
                "        sl = Slot(slot_id, s, e); self.store.add(sl); return sl\n"
            ),
        },
        "TOOL3_autonomous_timed_action": {
            "fees.py": (
                "def calc_fee_cents(amount_cents: int) -> int:\n"
                "    if isinstance(amount_cents, bool) or not isinstance(amount_cents, int): raise TypeError('int required')\n"
                "    if amount_cents <= 0: return 0\n"
                "    raw = (amount_cents * 25 + 5000) // 10000\n"
                "    return max(150, min(5000, raw))\n"
            ),
        },
    }
    all_ok = True
    for p in HARD_PROBES:
        ok, cat, det = verify_project_files(p["base_files"], p["target_files"], refs[p["id"]], p["regression_tests"], p["feature_tests"])
        print(f"  [SELF-TEST {'PASS' if ok else 'FAIL'}] {p['id']:32s} | {cat}: {det}")
        all_ok = all_ok and ok
    print(f"=== HARD SUITE SELF-TEST: {'6/6 ALL PASS' if all_ok else 'FAILED'} ===")
    return all_ok


def run_eval(model_key: str, tag: str, max_ctx: int = 16384) -> Dict[str, Any]:
    gpu_st = ensure_clean_gpu(min_free_mib=13500, kill_stale=True)
    model_id = "qwen4-35b-a3b-balanced" if model_key == "qwen4" else "inkling-2-mini-sq-10"
    print(f"=== HARD MULTI-FILE & TIMED-TOOL BENCH ({model_id} | {tag}) | free={gpu_st.get('free_mib')} MiB ===", flush=True)

    spec = importlib.util.spec_from_loader(
        "inkling_launcher",
        importlib.machinery.SourceFileLoader("inkling_launcher", os.path.join(os.environ.get('WSP_AI_ROOT', str(_home_nw / 'Workspace' / 'Research')), 'harness/dsh/inkling_launcher.pyw')),
    )
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)

    if model_key == "qwen4":
        orig_write = launcher.write_q4_cfg
        def _patched_write(ctx):
            orig_write(ctx)
            cfg = json.load(open(launcher.Q4_CFG, encoding="utf-8"))
            for k in ("args", "args_written"):
                a = cfg.get(k, [])
                if "--max-ctx" in a:
                    a[a.index("--max-ctx") + 1] = str(max_ctx)
            json.dump(cfg, open(launcher.Q4_CFG, "w", encoding="utf-8"), indent=1)
        launcher.write_q4_cfg = _patched_write

    srv = launcher.start_relay()
    sg = SpeedGuard(min_tps=4.5, max_vram_mib=15900, max_consecutive_slow=2)
    rows: List[Dict[str, Any]] = []
    t_all = time.time()
    try:
        launcher.stop_inkling()
        launcher.state["active_model"] = model_id
        launcher.state["qwen4_loop_passes"] = 2
        launcher.state["adaptive_loop"] = False
        launcher.state["adaptive_metacog"] = True
        launcher.state["adaptive_formatting"] = True
        launcher.state["wsp_in_loop"] = True
        launcher.state["whitematter_on"] = True
        launcher.state["two_pass_verify"] = True
        launcher.state["dead_end_pruning"] = True
        launcher.state["unlimited_thinking"] = True
        if model_key == "qwen4":
            launcher.start_qwen4(max_ctx)
        else:
            launcher.start_inkling(max_ctx)

        for prb in HARD_PROBES:
            t0 = time.time()
            wall_to = False
            try:
                content, reason, ttft, tps, nch, wall_to = stream_chat_split(
                    model_id,
                    [{"role": "user", "content": prb["prompt"]}],
                    max_tokens=4096,
                    reasoning_effort=("high" if model_key == "qwen4" else ""),
                    temperature=0.0,
                    max_wall_s=(240.0 if model_key == "qwen4" else 150.0),
                )
                ext = extract_project_files(content, reason, prb["target_files"])
                code_ok, cat, det = verify_project_files(
                    prb["base_files"], prb["target_files"], ext, prb["regression_tests"], prb["feature_tests"]
                )
                req_pats = prb.get("require_tool_patterns") or []
                full_out = content + "\n" + reason
                tool_hits = [bool(re.search(pat, full_out, re.I)) for pat in req_pats]
                tool_ok = all(tool_hits) if req_pats else True
                ok = code_ok and tool_ok
                if code_ok and not tool_ok:
                    cat = "TOOL_NOT_USED"
                    det = f"code PASS but missing live tool trace(s): {[p for p, h in zip(req_pats, tool_hits) if not h]}"
            except Exception as e:
                content, reason, ttft, tps, nch = "", "", 0.0, 0.0, 0
                ext, code_ok, tool_ok, ok, cat, det = {}, False, False, False, "RUNTIME_ERR", str(e)
            dt = round(time.time() - t0, 1)
            div = detect_thought_divergence(reason + "\n" + content, elapsed_s=dt)
            sg.record(prb["id"], tps, nch)
            row = {
                "id": prb["id"], "cat": prb["cat"], "ok": ok, "code_ok": code_ok, "tool_ok": tool_ok,
                "fail_cat": cat, "detail": det[:260], "dt_s": dt, "tps": tps, "chunks": nch,
                "wall_timeout": wall_to, "extracted_files": {k: len(v.splitlines()) for k, v in ext.items()},
                "divergence": div.get("kind", "clean"),
                "content_tail": content[-600:], "reason_tail": reason[-400:],
            }
            rows.append(row)
            print(
                f"  [{'PASS' if ok else 'FAIL'}] {prb['id']:32s} | {dt:5.1f}s | {tps:5.1f} tok/s | "
                f"code={'OK' if code_ok else 'NO'} tool={'OK' if tool_ok else 'NO'} | files={row['extracted_files']} | {cat}: {det[:85]}",
                flush=True,
            )

        hard_ok = sum(1 for r in rows[:3] if r["ok"])
        tool_ok_cnt = sum(1 for r in rows[3:] if r["ok"])
        tot_ok = hard_ok + tool_ok_cnt
        tot_s = round(time.time() - t_all, 1)
        summary = {
            "model": model_id, "tag": tag, "score": tot_ok, "max_score": len(rows),
            "hard_stitch": f"{hard_ok}/3", "timed_tools": f"{tool_ok_cnt}/3",
            "total_s": tot_s, "rows": rows,
        }
        out_dir = Q4_LEDGER if model_key == "qwen4" else INK_LEDGER
        os.makedirs(out_dir, exist_ok=True)
        out_p = os.path.join(out_dir, f"hard_stitch_tools_{model_key}_{tag}.json")
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(
            f"\n=== SUMMARY [{model_id} | {tag}]: {tot_ok}/{len(rows)} "
            f"(Hard 5-6 File={hard_ok}/3, Timed/Staged Tools={tool_ok_cnt}/3) in {tot_s}s | saved -> {out_p} ===",
            flush=True,
        )
        return summary
    finally:
        srv.shutdown()
        launcher.stop_inkling()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--model", choices=["qwen4", "inkling"], default="qwen4")
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--max-ctx", type=int, default=16384)
    args = ap.parse_args()
    if args.self_test:
        sys.exit(0 if run_self_test() else 1)
    run_eval(args.model, args.tag, max_ctx=args.max_ctx)
