#!/usr/bin/env python3
"""Live Verification of:
  1. Everyday 64K (`65536`) Context Speed & Reclaimed VRAM Expert Ratio (`--vram-reserve 640`, `--usage-swaps 256`)
  2. Direct Live I/O DRAG Pull (`/wsp/drag/mount`, `/wsp/drag/live_pull`, `/wsp/drag/ground`)
  3. Zero-Dump 14-File Multi-Domain Refactor using `<ground>` -> `<sweep>` -> `<pull>` -> `<focus>` (clearing exploratory tokens!)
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
from typing import Any, Dict

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

WSP_DIR = os.path.dirname(os.path.abspath(__file__))
Q4_LEDGER = os.path.join(WSP_DIR, "q4_surgery_ledger")
if WSP_DIR not in sys.path:
    sys.path.insert(0, WSP_DIR)

from eval_q4_stitch_project import extract_project_files, stream_chat_split
from local_gpu_guard import ensure_clean_gpu


REPO_14_FILES: Dict[str, str] = {
    "auth/__init__.py": "",
    "auth/tokens.py": (
        "import hashlib\n"
        "def make_token(user_id: str, secret: str) -> str:\n"
        "    return hashlib.sha256(f'{user_id}:{secret}'.encode()).hexdigest()[:24]\n"
    ),
    "auth/session.py": (
        "from auth.tokens import make_token\n"
        "class SessionStore:\n"
        "    def __init__(self, secret: str = 'dev'):\n"
        "        self._secret = secret; self._active = {}\n"
        "    def login(self, user_id: str) -> str:\n"
        "        tok = make_token(user_id, self._secret); self._active[tok] = user_id; return tok\n"
        "    def resolve(self, tok: str):\n"
        "        return self._active.get(tok)\n"
    ),
    "catalog/__init__.py": "",
    "catalog/items.py": (
        "from dataclasses import dataclass\n"
        "from decimal import Decimal\n\n"
        "@dataclass(frozen=True)\n"
        "class CatalogItem:\n"
        "    sku: str\n"
        "    name: str\n"
        "    price: Decimal\n"
        "    category: str = 'standard'\n"
    ),
    "catalog/repo.py": (
        "from typing import Dict, Optional\n"
        "from catalog.items import CatalogItem\n\n"
        "class CatalogRepo:\n"
        "    def __init__(self): self._items: Dict[str, CatalogItem] = {}\n"
        "    def add(self, item: CatalogItem) -> None: self._items[item.sku] = item\n"
        "    def get(self, sku: str) -> Optional[CatalogItem]: return self._items.get(sku)\n"
    ),
    "billing/__init__.py": "",
    "billing/rates.py": (
        "from decimal import Decimal\n"
        "REGION_TAX_RATES = {\n"
        "    'US': Decimal('0.08'),\n"
        "    'EU': Decimal('0.20'),\n"
        "    'UK': Decimal('0.20'),\n"
        "}\n"
        "EXEMPT_CATEGORIES = {'books', 'medical'}\n"
    ),
    "billing/tax.py": (
        "from decimal import Decimal, ROUND_HALF_UP\n"
        "from billing.rates import REGION_TAX_RATES\n\n"
        "def compute_tax(amount: Decimal, region: str) -> Decimal:\n"
        "    \"\"\"Compute regional tax rounded HALF_UP to 0.01.\"\"\"\n"
        "    rate = REGION_TAX_RATES.get(region.upper(), Decimal('0.00'))\n"
        "    return (amount * rate).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)\n"
    ),
    "notifications/__init__.py": "",
    "notifications/mailer.py": (
        "from dataclasses import dataclass\n"
        "from typing import List\n\n"
        "@dataclass(frozen=True)\n"
        "class ReceiptNotice:\n"
        "    user_id: str\n"
        "    order_id: str\n"
        "    summary: str\n\n"
        "class Mailer:\n"
        "    def __init__(self): self.sent: List[ReceiptNotice] = []\n"
        "    def send_receipt(self, user_id: str, order_id: str, summary: str) -> ReceiptNotice:\n"
        "        n = ReceiptNotice(user_id=user_id, order_id=order_id, summary=summary)\n"
        "        self.sent.append(n)\n"
        "        return n\n"
    ),
    "orders/__init__.py": "",
    "orders/checkout.py": (
        "from dataclasses import dataclass\n"
        "from decimal import Decimal\n"
        "from typing import Dict, Optional\n"
        "from catalog.repo import CatalogRepo\n"
        "from billing.tax import compute_tax\n"
        "from notifications.mailer import Mailer\n\n"
        "@dataclass(frozen=True)\n"
        "class OrderReceipt:\n"
        "    order_id: str\n"
        "    user_id: str\n"
        "    subtotal: Decimal\n"
        "    tax: Decimal\n"
        "    total: Decimal\n\n"
        "class CheckoutEngine:\n"
        "    def __init__(self, catalog: CatalogRepo, mailer: Optional[Mailer] = None):\n"
        "        self.catalog = catalog\n"
        "        self.mailer = mailer\n"
        "    def checkout(self, order_id: str, user_id: str, cart: Dict[str, int], region: str = 'US') -> OrderReceipt:\n"
        "        subtotal = Decimal('0.00')\n"
        "        for sku, qty in cart.items():\n"
        "            item = self.catalog.get(sku)\n"
        "            if item is None: raise KeyError(sku)\n"
        "            subtotal += item.price * qty\n"
        "        tax = compute_tax(subtotal, region)\n"
        "        total = subtotal + tax\n"
        "        rec = OrderReceipt(order_id=order_id, user_id=user_id, subtotal=subtotal, tax=tax, total=total)\n"
        "        if self.mailer is not None:\n"
        "            self.mailer.send_receipt(user_id, order_id, f'total={total}')\n"
        "        return rec\n"
    ),
    "tests/test_checkout.py": (
        "from decimal import Decimal\n"
        "from catalog.items import CatalogItem\n"
        "from catalog.repo import CatalogRepo\n"
        "from notifications.mailer import Mailer\n"
        "from orders.checkout import CheckoutEngine\n\n"
        "def run_existing_tests():\n"
        "    cat = CatalogRepo()\n"
        "    cat.add(CatalogItem('G1', 'Gadget', Decimal('50.00'), 'standard'))\n"
        "    m = Mailer()\n"
        "    eng = CheckoutEngine(cat, mailer=m)\n"
        "    r = eng.checkout('o1', 'u1', {'G1': 2}, region='US')\n"
        "    assert r.subtotal == Decimal('100.00') and r.tax == Decimal('8.00') and r.total == Decimal('108.00')\n"
        "    assert len(m.sent) == 1 and '108.00' in m.sent[0].summary\n"
    ),
}

FINAL_VERIFY_SCRIPT = (
    "from decimal import Decimal\n"
    "from auth.session import SessionStore\n"
    "from catalog.items import CatalogItem\n"
    "from catalog.repo import CatalogRepo\n"
    "from billing.tax import compute_tax\n"
    "from notifications.mailer import Mailer\n"
    "from orders.checkout import CheckoutEngine\n"
    "from tests.test_checkout import run_existing_tests\n"
    "# 1. Existing regression tests + untouched auth domain!\n"
    "run_existing_tests()\n"
    "ss = SessionStore(); assert ss.resolve(ss.login('alice')) == 'alice'\n"
    "# 2. Backward-compat compute_tax(amount, region) AND new category exemption!\n"
    "assert compute_tax(Decimal('100.00'), 'EU') == Decimal('20.00')\n"
    "assert compute_tax(Decimal('100.00'), 'EU', category='books') == Decimal('0.00')\n"
    "assert compute_tax(Decimal('100.00'), 'US', category='medical') == Decimal('0.00')\n"
    "assert compute_tax(Decimal('100.00'), 'US', category='standard') == Decimal('8.00')\n"
    "# 3. Cross-domain checkout with mixed taxable + exempt items & receipt summary!\n"
    "cat = CatalogRepo()\n"
    "cat.add(CatalogItem('B1', 'Book', Decimal('30.00'), 'books'))\n"
    "cat.add(CatalogItem('M1', 'MedKit', Decimal('40.00'), 'medical'))\n"
    "cat.add(CatalogItem('L1', 'Laptop', Decimal('100.00'), 'electronics'))\n"
    "m = Mailer()\n"
    "eng = CheckoutEngine(cat, mailer=m)\n"
    "r = eng.checkout('o2', 'u2', {'B1': 1, 'M1': 1, 'L1': 1}, region='EU')\n"
    "# Only Laptop (100.00) is taxed at 20% EU -> tax = 20.00, subtotal = 170.00, total = 190.00!\n"
    "assert r.subtotal == Decimal('170.00'), r\n"
    "assert r.tax == Decimal('20.00'), r\n"
    "assert r.total == Decimal('190.00'), r\n"
    "assert len(m.sent) == 1 and '190.00' in m.sent[0].summary and 'tax=20.00' in m.sent[0].summary, m.sent\n"
    "print('ALL_14FILE_DRAG_TESTS_PASS!')\n"
)


def _post_json(path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    req = urllib.request.Request(
        f"http://127.0.0.1:8089{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as r:
        return json.loads(r.read().decode("utf-8"))


def main():
    gpu_st = ensure_clean_gpu(min_free_mib=13500, kill_stale=True)
    print(f"=== 64K EVERYDAY SPEED + 14-FILE DRAG VERIFICATION | free={gpu_st.get('free_mib')} MiB ===", flush=True)

    spec = importlib.util.spec_from_loader(
        "inkling_launcher",
        importlib.machinery.SourceFileLoader("inkling_launcher", os.path.join(os.environ.get('WSP_AI_ROOT', str(_home_nw / 'Workspace' / 'Research')), 'harness/dsh/inkling_launcher.pyw')),
    )
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)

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
        # Boot at FULL EVERYDAY 64K CONTEXT (65536) using tuned --vram-reserve 640 & --usage-swaps 256!
        launcher.start_qwen4(65536)

        # Read exact VRAM expert residency from qwen4-engine.log!
        eng_log = open(os.path.join(os.environ.get('WSP_AI_ROOT', str(_home_nw / 'Workspace' / 'Research')), 'harness/dsh/qwen4-engine.log'), encoding="utf-8", errors="replace").read()
        tier_lines = [ln.strip() for ln in eng_log.splitlines() if "q4lite tier:" in ln or "experts:" in ln or "kv:" in ln][-4:]
        print("  [64K ENGINE MEMORY]", flush=True)
        for tl in tier_lines:
            print(f"    {tl}", flush=True)

        # Materialize the 14-file repo in tmpdir & mount in Live DRAG!
        with tempfile.TemporaryDirectory(prefix="q4_drag14_") as tmp:
            for rel, src in REPO_14_FILES.items():
                p = str(_nw.safe_path(tmp,rel))
                os.makedirs(os.path.dirname(p), exist_ok=True)
                with open(p, "w", encoding="utf-8") as f:
                    f.write(src)

            mnt = _post_json("/wsp/drag/mount", {
                "root": tmp,
                "force": True,
                "grounding": {
                    "why": "E-commerce multi-domain service with strict Decimal financial accuracy and backward-compatible APIs.",
                    "what": "Support category-based tax exemptions (EXEMPT_CATEGORIES) per line item during checkout and include tax in receipt summary.",
                    "invariants": "compute_tax(amount, region) MUST stay backward-compatible when category is omitted; NEVER break auth/ or tests/test_checkout.py.",
                },
            })
            print(f"  [DRAG MOUNT] {mnt['index']}", flush=True)

            # Test Direct Live I/O DRAG Auto-Pull endpoint (<5ms!)
            lp = _post_json("/wsp/drag/live_pull", {
                "text": "Let's check tax.py and CheckoutEngine so exempt books don't get taxed and Mailer logs tax.",
                "push_gpu": True,
            })
            print(f"  [LIVE I/O DRAG PULL] matched={lp['matched']} in {lp['ms']}ms | files={lp['files']} | connected={lp['connected'][:5]}", flush=True)
            assert lp["matched"] and "billing/tax.py" in lp["files"] and "orders/checkout.py" in lp["files"], lp

            # Now give Qwen4 ZERO pasted files — force it to use <ground> -> <sweep> -> <pull> -> <focus> -> edit!
            prompt = (
                "A 14-file multi-domain Python codebase is mounted in your Connection Lookup Table (NO files are pasted here).\n"
                "Follow this exact DRAG workflow:\n"
                "1. Call `<ground>show</ground>` to anchor on the project's WHY/WHAT/WHO/WHERE/INVARIANTS.\n"
                "2. Call `<sweep>tax exemption checkout receipt</sweep>` to find all connected files, callers & invariants.\n"
                "3. Call `<pull>` ONLY on the relevant files you need (`billing/rates.py`, `billing/tax.py`, `orders/checkout.py`).\n"
                "4. Call `<focus>goal=Add category tax exemptions and receipt tax summary | keep=billing/tax.py,orders/checkout.py | plan=1) add optional category to compute_tax using EXEMPT_CATEGORIES; 2) compute per-item tax in CheckoutEngine.checkout and format mailer summary as f'total={total}, tax={tax}'</focus>` to CLEAR exploration tokens while preserving your 5W Grounding Anchor & target files.\n"
                "5. Output ONLY the two updated complete files in fenced Python blocks labeled `# FILE: billing/tax.py` and `# FILE: orders/checkout.py`."
            )
            t0 = time.time()
            content, reason, ttft, tps, nch, wall_to = stream_chat_split(
                "qwen4-35b-a3b-balanced",
                [{"role": "user", "content": prompt}],
                max_tokens=4096,
                reasoning_effort="high",
                temperature=0.0,
                max_wall_s=240.0,
            )
            dt = round(time.time() - t0, 1)
            full_out = content + "\n" + reason
            used_ground = "5W LONG-HORIZON GROUNDING ANCHOR" in full_out
            used_sweep = "DRAG SWEEP" in full_out
            used_pull = "DRAG PULL" in full_out
            used_focus = "FOCUS CONTEXT LOCKED" in full_out

            st_after = json.loads(urllib.request.urlopen("http://127.0.0.1:8089/wsp/status", timeout=5).read().decode("utf-8"))
            drag_st = st_after.get("drag", {})

            ext = extract_project_files(content, reason, ["billing/tax.py", "orders/checkout.py"])
            code_ok = False
            test_detail = ""
            if len(ext) == 2:
                for rel, src in ext.items():
                    with open(str(_nw.safe_path(tmp,rel)), "w", encoding="utf-8") as f:
                        f.write(src)
                env = dict(os.environ)
                env["PYTHONPATH"] = tmp
                pr = _nw.evaluate(FINAL_VERIFY_SCRIPT, cwd=tmp, timeout=8.0)
                code_ok = (pr.returncode == 0)
                test_detail = (pr.stdout.strip() or pr.stderr.strip().splitlines()[-1]) if (pr.stdout.strip() or pr.stderr.strip()) else "FAIL"
            else:
                test_detail = f"missing files: extracted={list(ext.keys())}"

            summary = {
                "ctx": 65536,
                "engine_memory": tier_lines,
                "live_io_pull_ms": lp["ms"],
                "dt_s": dt,
                "ttft_ms": ttft,
                "tps_64k": tps,
                "chunks": nch,
                "wall_timeout": wall_to,
                "used_tools": {"ground": used_ground, "sweep": used_sweep, "pull": used_pull, "focus": used_focus},
                "drag_stats": drag_st,
                "extracted_files": {k: len(v.splitlines()) for k, v in ext.items()},
                "code_ok": code_ok,
                "test_detail": test_detail,
                "all_pass": bool(code_ok and used_ground and used_sweep and used_pull and used_focus),
            }
            out_p = os.path.join(Q4_LEDGER, "drag_64k_14file_verify.json")
            with open(out_p, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)
            print(
                f"\n=== 64K + 14-FILE DRAG RESULT: {'ALL PASS!' if summary['all_pass'] else 'PARTIAL'} | "
                f"64K speed={tps} tok/s | dt={dt}s | tools={summary['used_tools']} | "
                f"focus_tokens_cleared={drag_st.get('focus_tokens_cleared')} | tests={test_detail} ===",
                flush=True,
            )
    finally:
        srv.shutdown()
        launcher.stop_inkling()


if __name__ == "__main__":
    main()
