"""Schedule ordered stages and encode streaming status, note and movement state."""

from __future__ import annotations
import ast
from workshop_core.port import (RollingNoteStore, WspPortShared, WspLivePortClient, WspInlineCoProcessor)

__all__ = ["RollingNoteStore", "WspPortShared", "WspLivePortClient", "WspInlineCoProcessor",
    "encode_text_vec", "compute_code_syntax_state", "LoopActionScheduler", "EphemeralTaskTimer",
    "MetacogDopamineController", "detect_thought_divergence"]


import hashlib


import math


import re


import time

from typing import Any, Dict, List, Optional, Tuple

def encode_text_vec(text: str, dim: int) -> List[float]:
    """Hash tokens for telemetry. Each additional block of 32 coordinates uses a separate seed."""
    from collections import Counter
    if type(dim) is not int or not 1<=dim<=65536 or type(text)is not str or len(text)>65536:
        raise ValueError("Check the telemetry vector dimensions")
    vec = [0.0] * dim
    tokens = Counter(re.findall(r"[A-Za-z0-9_]+|[^\s]", text.lower()))
    if len(tokens)*dim>2**24:
        raise ValueError("Split the text or reduce the diagnostic width")
    for tok,n in tokens.items():
        raw=tok.encode("utf-8")
        first=hashlib.blake2b(raw,digest_size=32).digest()
        for start in range(0,dim,32):
            h=first if start==0 else hashlib.blake2b(first+start.to_bytes(4,"little"),digest_size=32).digest()
            for j,b in enumerate(h[:dim-start]):
                sign=1.0 if b>>(j%8)&1 else -1.0
                vec[start+j]+=n*sign*(b/255.0+0.25)
    norm = math.sqrt(sum((v * v for v in vec))) + 1e-08
    return [v / norm for v in vec]


_TAG_NAMES = (
    "calc",
    "solve",
    "py",
    "test",
    "check",
    "timer",
    "stages",
    "stage",
    "sweep",
    "pull",
    "focus",
    "ground",
    "delegate",
    "pool",
    "swap_pool",
    "return_pool",
    "web",
    "see",
    "video",
    "audio",
    "gauntlet",
    "sim",
    "3d",
    "swap",
    "date",
    "bool",
    "note",
    "recall",
    "acct",
    "plan",
    "step",
    "done",
    "count",
    "verify",
    "exec",
)

_CONTAINER_TAGS = (
    "swap_pool",
    "return_pool",
    "delegate",
    "plan",
    "stages",
    "focus",
    "note",
    "check",
    "see",
    "video",
    "audio",
    "gauntlet",
)

_SIMPLE_TAGS = tuple((t for t in _TAG_NAMES if t not in _CONTAINER_TAGS))

_SIMPLE_OPEN = "(?:" + "|".join((f"<{t}>" for t in _SIMPLE_TAGS)) + ")"

INLINE_TAG_RE = re.compile(
    "<("
    + "|".join(_CONTAINER_TAGS)
    + ")>(.*?)</\\1>|<("
    + "|".join(_SIMPLE_TAGS)
    + ")>((?:(?!"
    + _SIMPLE_OPEN
    + ").)*?)</\\3>",
    re.DOTALL | re.IGNORECASE,
)

_PY_FORBIDDEN_CALLS = {
    "eval",
    "exec",
    "compile",
    "__import__",
    "open",
    "input",
    "breakpoint",
    "system",
    "popen",
    "spawn",
    "remove",
    "unlink",
    "rmdir",
    "rmtree",
    "chdir",
}

_PY_FORBIDDEN_IMPORTS = {
    "os",
    "sys",
    "subprocess",
    "shutil",
    "socket",
    "urllib",
    "http",
    "requests",
    "ctypes",
    "pathlib",
    "importlib",
    "multiprocessing",
    "threading",
    "signal",
}

_SIMPLE_BINOP_RE = re.compile(
    "^\\s*(-?\\d+(?:\\.\\d+)?)\\s*([+\\-*/])\\s*(-?\\d+(?:\\.\\d+)?)\\s*$"
)

_SIMPLE_SQRT_RE = re.compile("^\\s*sqrt\\(\\s*(\\d+(?:\\.\\d+)?)\\s*\\)\\s*$", re.I)


def compute_code_syntax_state(
    text: str, verify_pending: int = 0
) -> Tuple[int, int, int, int, int, int, int, int]:
    """Compute live (paren, bracket, brace, indent, in_str, in_code, unclosed_tag, verify_pending) for Q_code."""
    paren = bracket = brace = 0
    in_str = 0
    str_ch = ""
    esc = False
    for ch in text[-2048:]:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == str_ch:
                in_str = 0
            continue
        if ch in ("'", '"'):
            in_str = 1
            str_ch = ch
        elif ch == "(":
            paren += 1
        elif ch == ")":
            paren -= 1
        elif ch == "[":
            bracket += 1
        elif ch == "]":
            bracket -= 1
        elif ch == "{":
            brace += 1
        elif ch == "}":
            brace -= 1
    last_line = text.rsplit("\n", 1)[-1]
    indent = (len(last_line) - len(last_line.lstrip(" "))) // 4
    in_code = 1 if text.count("```") % 2 == 1 else 0
    ast_err = 0
    blocks = re.findall("```(?:python|py)[^\\n]*\\n(.*?)```", text[-8192:], flags=re.S | re.I)
    for blk in blocks:
        bsrc = blk.strip()
        if not bsrc:
            continue
        try:
            ast.parse(bsrc)
        except SyntaxError:
            ast_err = 1
            break
    unclosed_tag = (
        1
        if re.search(
            "<(calc|solve|py|test|check|timer|stages|stage|sweep|pull|focus|ground|delegate|pool|swap_pool|return_pool|web|see|sim|3d|swap|date|bool|note|recall|acct|plan|step|done|count|verify|exec)>(?:(?!</\\1>).)*$",
            text,
            re.S | re.I,
        )
        else 0
    )
    return (
        paren,
        bracket,
        brace,
        indent,
        in_str,
        in_code + 2 * ast_err,
        unclosed_tag,
        int(verify_pending),
    )


def _strip_code_fences(code: str) -> str:
    m = re.search("```(?:python)?\\s*(.*?)```", code, flags=re.S | re.I)
    return m.group(1).strip() if m else code.strip()


def _verify_py_ast(code: str) -> Tuple[bool, str]:
    """Pass-1 static AST + safety verifier for `<py>` commands."""
    src = _strip_code_fences(code)
    if not src:
        return (False, "empty python block")
    if len(src) > 8000:
        return (False, "code block exceeds 8000-char safety limit")
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        return (False, f"SyntaxError line {e.lineno}: {e.msg}")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for al in node.names:
                root = al.name.split(".")[0]
                if root in _PY_FORBIDDEN_IMPORTS:
                    return (
                        False,
                        f"blocked import '{root}' in sandboxed <py> — skip <py> for '{root}' modules and emit your complete final code directly",
                    )
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in _PY_FORBIDDEN_IMPORTS:
                return (
                    False,
                    f"blocked import '{root}' in sandboxed <py> — skip <py> for '{root}' modules and emit your complete final code directly",
                )
        elif isinstance(node, ast.Call):
            fn = node.func
            name = (
                fn.id
                if isinstance(fn, ast.Name)
                else fn.attr
                if isinstance(fn, ast.Attribute)
                else ""
            )
            if name in _PY_FORBIDDEN_CALLS:
                return (False, f"blocked call '{name}()' in sandboxed <py>")
    return (True, f"AST safe ({len(tree.body)} stmts)")


_CHECK_FORBIDDEN_IMPORTS = {
    "subprocess",
    "shutil",
    "socket",
    "urllib",
    "http",
    "requests",
    "ctypes",
    "multiprocessing",
    "signal",
    "webbrowser",
    "ftplib",
    "smtplib",
}

_CHECK_FORBIDDEN_CALLS = {
    "eval",
    "exec",
    "compile",
    "__import__",
    "input",
    "breakpoint",
    "system",
    "popen",
    "spawn",
    "spawnv",
    "spawnl",
    "remove",
    "unlink",
    "rmdir",
    "rmtree",
    "chdir",
    "chmod",
    "chown",
    "kill",
    "fork",
    "execv",
    "execl",
}

_CHECK_FILE_HDR_RE = re.compile(
    "^\\s*#\\s*(?:FILE|FILENAME|PATH)\\s*:\\s*([A-Za-z0-9_./\\\\-]+\\.py)\\s*$", re.I
)

_CHECK_TEST_HDR_RE = re.compile("^\\s*#\\s*TEST(?:S)?\\s*:?\\s*$", re.I)


class LoopActionScheduler:
    """In-loop Multi-Order Planned Execution Clock, Self-Timer & Staged Pipeline Engine.

    Timers are for PLANNING & EXECUTING multi-order actions (NEVER artificial caps!):
      - Start/check/cancel named wall-clock timers (`<timer>start NAME [budget=30s] [on_expire=ACTION]</timer>`)
      - Single timed self-actions (`<timer>after 15s: run:check_ast</timer>`)
      - True **Multi-Order Chained Execution** (`<timer>plan 5s: run:sweep | +10s: run:pull:config.py | +15s: stage:L2</timer>`
        or `<timer>after 8s: run:sweep -> then 12s: run:check_ast -> then 15s: stage:L2</timer>`) where Order N+1
        arms automatically when Order N fires!
      - Periodic interval self-actions (`<timer>every 25s [x3]: run:check_ast</timer>`)
      - Stage-event triggers (`<timer>on_stage L2: run:pull:entities.py</timer>`, `<timer>on_done L1: run:check_ast</timer>`)
      - Multi-level hierarchical stages (`<stages>L1: Audit [run:sweep] (20s) | L1.1: Map | L2: Build (60s)</stages>`, `<stage>done L1</stage>`)
    All fired cues & clock beacons are ephemeral and auto-stripped on later rounds so KV stays lean!
    """

    def __init__(self, t_origin: Optional[float] = None):
        self.t_origin = t_origin if t_origin is not None else time.monotonic()
        self.timers: Dict[str, Dict[str, Any]] = {}
        self.scheduled_actions: List[Dict[str, Any]] = []
        self.event_triggers: List[Dict[str, Any]] = []
        self.fired_actions: List[Dict[str, Any]] = []
        self.stages: List[Dict[str, Any]] = []
        self.current_stage_idx: int = -1
        self._action_seq = 0

    def active_s(self) -> float:
        return max(0.0, time.monotonic() - self.t_origin)

    @staticmethod
    def _parse_seconds(tok: str, default_s: float = 30.0) -> float:
        m = re.search(
            "(\\d+(?:\\.\\d+)?)\\s*(ms|s|sec|secs|m|min|mins)?", (tok or "").strip(), re.I
        )
        if not m:
            return default_s
        val = float(m.group(1))
        unit = (m.group(2) or "s").lower()
        if unit == "ms":
            return max(0.2, val / 1000.0)
        if unit.startswith("m"):
            return max(1.0, val * 60.0)
        return max(0.5, val)

    def _enqueue_order(
        self,
        delay_s: float,
        action: str,
        source: str = "after",
        order_chain: Optional[List[Tuple[float, str]]] = None,
        repeat_every_s: float = 0.0,
        repeat_left: int = 0,
        order_level: int = 1,
    ) -> Dict[str, Any]:
        now = time.monotonic()
        delay_s = min(3600.0, max(0.2, float(delay_s)))
        self._action_seq += 1
        aid = f"o{order_level}_{self._action_seq}"
        rec = {
            "id": aid,
            "fire_at": now + delay_s,
            "delay_s": round(delay_s, 1),
            "action": (action or "").strip()[:320],
            "source": source,
            "order_level": order_level,
            "chain": list(order_chain) if order_chain else [],
            "repeat_every_s": round(float(repeat_every_s), 1) if repeat_every_s else 0.0,
            "repeat_left": int(repeat_left),
            "fired": False,
        }
        self.scheduled_actions.append(rec)
        return rec

    def _fire_stage_triggers(self, event_kind: str, stage_name: str) -> List[str]:
        """Arm/collect any `on_stage` or `on_done` conditional orders matching `stage_name`."""
        fired_now: List[str] = []
        want = (stage_name or "").strip().lower()
        for trig in self.event_triggers:
            if trig.get("fired"):
                continue
            if trig.get("event") == event_kind and trig.get("stage", "").lower() == want:
                trig["fired"] = True
                self._enqueue_order(
                    0.2, trig["action"], source=f"{event_kind}:{stage_name}", order_level=2
                )
                fired_now.append(trig["action"])
        return fired_now

    def handle_timer_tag(self, payload: str) -> Tuple[bool, str]:
        p = (payload or "").strip()
        if not p:
            return (
                False,
                "use `<timer>plan 5s: run:sweep | +10s: run:check_ast | +15s: stage:next</timer>`, `<timer>after 15s: ACTION [-> then 10s: ACTION2]</timer>`, `<timer>every 25s [x3]: ACTION</timer>`, `<timer>on_stage L2: ACTION</timer>`, `<timer>start NAME budget=30s on_expire=ACTION</timer>`, `<timer>check</timer>`, or `<timer>cancel NAME</timer>`",
            )
        now = time.monotonic()
        m_plan = re.match("^(?:plan|chain|sequence|orders?)\\s+(.+)$", p, re.I | re.S)
        if m_plan:
            steps_raw = [
                x.strip()
                for x in re.split("(?:\\s*\\|\\s*|\\s*->\\s*|\\n+)", m_plan.group(1).strip())
                if x.strip()
            ]
            parsed_chain: List[Tuple[float, str]] = []
            for st in steps_raw[:10]:
                ms = re.match(
                    "^(?:then\\s+|after\\s+|in\\s+)?\\+?\\s*(\\d+(?:\\.\\d+)?\\s*(?:ms|s|sec|secs|m|min)?)\\s*[:\\-]\\s*(.+)$",
                    st,
                    re.I | re.S,
                )
                if ms:
                    parsed_chain.append(
                        (self._parse_seconds(ms.group(1), 10.0), ms.group(2).strip()[:320])
                    )
                elif st:
                    parsed_chain.append((10.0, st[:320]))
            if not parsed_chain:
                return (
                    False,
                    "provide timed steps like `plan 5s: run:sweep | +10s: run:check_ast | +15s: stage:next`",
                )
            d0, a0 = parsed_chain[0]
            rest_chain = parsed_chain[1:]
            rec = self._enqueue_order(d0, a0, source="plan", order_chain=rest_chain, order_level=1)
            chain_desc = " -> ".join((f"+{d:.0f}s:{a[:40]}" for d, a in parsed_chain))
            return (
                True,
                f"[MULTI-ORDER PLAN ARMED id={rec['id']} ({len(parsed_chain)} orders): {chain_desc}]",
            )
        m_every = re.match(
            "^every\\s+(\\d+(?:\\.\\d+)?\\s*(?:ms|s|sec|secs|m|min)?)\\s*(?:(?:\\[?x(\\d+)\\]?|times\\s*=\\s*(\\d+)))?\\s*[:\\-]?\\s+(.+)$",
            p,
            re.I | re.S,
        )
        if m_every:
            iv_s = max(2.0, min(600.0, self._parse_seconds(m_every.group(1), 25.0)))
            reps = int(m_every.group(2) or m_every.group(3) or 5)
            reps = max(1, min(12, reps))
            act = m_every.group(4).strip()[:320]
            rec = self._enqueue_order(
                iv_s, act, source="every", repeat_every_s=iv_s, repeat_left=reps - 1, order_level=1
            )
            return (
                True,
                f"[RECURRING ORDER ARMED id={rec['id']} | every {iv_s:.1f}s (x{reps}): {act}]",
            )
        m_ev = re.match(
            "^(on_stage|on_done)\\s+([A-Za-z0-9_.\\-]+)\\s*[:\\-]\\s*(.+)$", p, re.I | re.S
        )
        if m_ev:
            ev_k = m_ev.group(1).lower()
            st_nm = m_ev.group(2).strip()
            act = m_ev.group(3).strip()[:320]
            self.event_triggers.append(
                {"event": ev_k, "stage": st_nm, "action": act, "fired": False}
            )
            return (True, f"[EVENT ORDER ARMED {ev_k}({st_nm}) -> {act}]")
        m_after = re.match(
            "^(?:after|in)\\s+(\\d+(?:\\.\\d+)?\\s*(?:ms|s|sec|secs|m|min)?)\\s*[:\\-]?\\s+(.+)$",
            p,
            re.I | re.S,
        )
        if m_after:
            delay_s = min(3600.0, self._parse_seconds(m_after.group(1), 15.0))
            body = m_after.group(2).strip()
            segs = [x.strip() for x in re.split("\\s*->\\s*(?:then\\s+)?", body) if x.strip()]
            a0 = segs[0][:320]
            rest_chain: List[Tuple[float, str]] = []
            for seg in segs[1:8]:
                ms = re.match(
                    "^(?:after\\s+|in\\s+)?\\+?\\s*(\\d+(?:\\.\\d+)?\\s*(?:ms|s|sec|secs|m|min)?)\\s*[:\\-]\\s*(.+)$",
                    seg,
                    re.I | re.S,
                )
                if ms:
                    rest_chain.append(
                        (self._parse_seconds(ms.group(1), 10.0), ms.group(2).strip()[:320])
                    )
                else:
                    rest_chain.append((10.0, seg[:320]))
            rec = self._enqueue_order(
                delay_s, a0, source="after", order_chain=rest_chain, order_level=1
            )
            ch_txt = f" (+{len(rest_chain)} chained follow-up order(s))" if rest_chain else ""
            return (
                True,
                f"[TIMER ORDER ARMED id={rec['id']} | fires in {delay_s:.1f}s (at active ~{self.active_s() + delay_s:.0f}s): {a0}{ch_txt}]",
            )
        m_start = re.match("^start\\s+([A-Za-z0-9_.\\-]+)(.*)$", p, re.I | re.S)
        if m_start:
            name = m_start.group(1).strip()
            rest = m_start.group(2).strip()
            budget_s = 35.0
            on_expire = ""
            mb = re.search(
                "(?:budget|for)\\s*=?\\s*(\\d+(?:\\.\\d+)?\\s*(?:ms|s|sec|m|min)?)", rest, re.I
            )
            if mb:
                budget_s = min(3600.0, self._parse_seconds(mb.group(1), 35.0))
            else:
                mb2 = re.match("^(\\d+(?:\\.\\d+)?\\s*(?:s|sec|m|min))", rest, re.I)
                if mb2:
                    budget_s = min(3600.0, self._parse_seconds(mb2.group(1), 35.0))
            me = re.search("(?:on_expire|then|action)\\s*[:=]\\s*(.+)$", rest, re.I | re.S)
            if me:
                on_expire = me.group(1).strip()[:320]
            self.timers[name] = {
                "name": name,
                "started_at": now,
                "budget_s": round(budget_s, 1),
                "deadline": now + budget_s,
                "on_expire": on_expire,
                "active": True,
                "expired_fired": False,
            }
            if on_expire:
                self._enqueue_order(budget_s, on_expire, source=f"timer:{name}", order_level=1)
            extra = f" | on_expire={on_expire}" if on_expire else ""
            return (
                True,
                f"[TIMER STARTED '{name}' | target={budget_s:.1f}s | task_active={self.active_s():.1f}s{extra}]",
            )
        m_cancel = re.match("^(?:cancel|stop)\\s+([A-Za-z0-9_.\\-]+)$", p, re.I)
        if m_cancel:
            name = m_cancel.group(1).strip()
            if name.lower() == "all":
                for t in self.timers.values():
                    t["active"] = False
                for act in self.scheduled_actions:
                    if not act.get("fired"):
                        act["fired"] = True
                        act["cancelled"] = True
                return (
                    True,
                    f"[ALL TIMERS & PENDING ORDERS CANCELLED | task_active={self.active_s():.1f}s]",
                )
            t = self.timers.get(name)
            cancelled_act = False
            for act in self.scheduled_actions:
                if (act.get("source") == f"timer:{name}" or act.get("id") == name) and (
                    not act.get("fired")
                ):
                    act["fired"] = True
                    act["cancelled"] = True
                    cancelled_act = True
            if t is None:
                if cancelled_act:
                    return (
                        True,
                        f"[ORDER '{name}' CANCELLED | task_active={self.active_s():.1f}s]",
                    )
                return (True, f"[TIMER '{name}' not found | task_active={self.active_s():.1f}s]")
            el = now - t["started_at"]
            t["active"] = False
            return (
                True,
                f"[TIMER CANCELLED '{name}' after {el:.1f}s | task_active={self.active_s():.1f}s]",
            )
        m_chk = re.match("^(?:check|status)(?:\\s+([A-Za-z0-9_.\\-]+))?$", p, re.I)
        if m_chk:
            target = (m_chk.group(1) or "").strip()
            parts = [f"task_active={self.active_s():.1f}s"]
            for nm, t in self.timers.items():
                if target and nm != target:
                    continue
                if not t["active"]:
                    continue
                el = now - t["started_at"]
                rem = max(0.0, t["deadline"] - now)
                parts.append(f"{nm}: {el:.1f}s/{t['budget_s']:.0f}s (rem={rem:.1f}s)")
            pend = [a for a in self.scheduled_actions if not a.get("fired")]
            if pend:
                nxt = min(pend, key=lambda x: x["fire_at"])
                parts.append(
                    f"pending_orders={len(pend)} (next: {nxt['id']} in {max(0.0, nxt['fire_at'] - now):.1f}s -> {nxt['action'][:45]})"
                )
            return (True, "[" + " | ".join(parts) + "]")
        return (False, f"unrecognized <timer> command: {p[:80]}")

    def handle_stages_tag(self, payload: str) -> Tuple[bool, str]:
        """Parse multi-level hierarchical stages with optional `[action]` and `(Ns)` target duration.
        Example: `L1: Audit [run:sweep] (20s) | L1.1: Map | L2: Core Build (60s) | L3: Verify [run:check_ast] (25s)`
        """
        raw = [x.strip() for x in re.split("[\\n|;]+", (payload or "").strip()) if x.strip()]
        if not raw:
            return (
                False,
                "provide `|` or newline-separated stages, e.g. `L1: Audit [run:sweep] (20s) | L2: Build (60s) | L3: Verify [run:check_ast] (25s)`",
            )
        self.stages = []
        for idx, item in enumerate(raw[:12]):
            ma = re.search("\\[([^\\[\\]]+)\\]", item)
            stage_act = ma.group(1).strip() if ma else ""
            clean = re.sub("\\[[^\\[\\]]+\\]", "", item).strip()
            mb = re.search("\\((\\d+(?:\\.\\d+)?\\s*(?:s|sec|m|min))\\)", clean, re.I)
            budget_s = min(900.0, self._parse_seconds(mb.group(1), 45.0)) if mb else 45.0
            clean = re.sub(
                "\\(\\d+(?:\\.\\d+)?\\s*(?:s|sec|m|min)\\)", "", clean, flags=re.I
            ).strip()
            if ":" in clean and len(clean.split(":", 1)[0]) <= 24:
                sname, desc = clean.split(":", 1)
                sname, desc = (sname.strip(), desc.strip())
            else:
                sname, desc = (f"L{idx + 1}", clean)
            self.stages.append(
                {
                    "idx": idx + 1,
                    "name": sname,
                    "desc": desc,
                    "budget_s": round(budget_s, 1),
                    "action": stage_act,
                    "status": "pending",
                    "summary": "",
                }
            )
        self.current_stage_idx = 0
        self.stages[0]["status"] = "active"
        next_hint = (
            f"stage:{self.stages[1]['name']}"
            if len(self.stages) > 1
            else f"checkpoint:{self.stages[0]['name']}"
        )
        self.handle_timer_tag(
            f"start stage_{self.stages[0]['name']} budget={self.stages[0]['budget_s']}s on_expire={next_hint}"
        )
        if self.stages[0]["action"]:
            self._enqueue_order(
                0.2,
                self.stages[0]["action"],
                source=f"stage_enter:{self.stages[0]['name']}",
                order_level=1,
            )
        self._fire_stage_triggers("on_stage", self.stages[0]["name"])
        st_list = " -> ".join((f"{s['name']}({s['budget_s']:.0f}s)" for s in self.stages))
        return (
            True,
            f"[MULTI-LEVEL STAGES ARMED ({len(self.stages)}): {st_list} | ACTIVE: {self.stages[0]['name']} — {self.stages[0]['desc']} (target {self.stages[0]['budget_s']:.0f}s)]",
        )

    def handle_stage_tag(self, payload: str) -> Tuple[bool, str]:
        p = (payload or "").strip()
        if not self.stages:
            return (True, f"[STAGE LOGGED (no <stages> armed)] {p}")
        if not p or p.lower() == "status":
            cur = (
                self.stages[self.current_stage_idx]
                if 0 <= self.current_stage_idx < len(self.stages)
                else None
            )
            done_n = sum((1 for s in self.stages if s["status"] == "done"))
            return (
                True,
                f"[STAGES {done_n}/{len(self.stages)} done | active={(cur['name'] if cur else 'NONE')} | task_active={self.active_s():.1f}s]",
            )
        m_done = re.match(
            "^(?:done|complete|finish|next)(?:\\s+([A-Za-z0-9_.\\-]+))?\\s*[:\\-]?\\s*(.*)$",
            p,
            re.I | re.S,
        )
        m_start = re.match("^start\\s+([A-Za-z0-9_.\\-]+)\\s*[:\\-]?\\s*(.*)$", p, re.I | re.S)
        if m_start:
            want = m_start.group(1).strip().lower()
            for i, s in enumerate(self.stages):
                if s["name"].lower() == want or f"l{s['idx']}" == want:
                    self.current_stage_idx = i
                    s["status"] = "active"
                    next_hint = (
                        f"stage:{self.stages[i + 1]['name']}"
                        if i + 1 < len(self.stages)
                        else f"checkpoint:{s['name']}"
                    )
                    self.handle_timer_tag(
                        f"start stage_{s['name']} budget={s['budget_s']}s on_expire={next_hint}"
                    )
                    if s.get("action"):
                        self._enqueue_order(
                            0.2, s["action"], source=f"stage_enter:{s['name']}", order_level=1
                        )
                    self._fire_stage_triggers("on_stage", s["name"])
                    return (
                        True,
                        f"[STAGE ACTIVE: {s['name']} — {s['desc']} (target {s['budget_s']:.0f}s | task_active={self.active_s():.1f}s)]",
                    )
            return (False, f"unknown stage '{want}'")
        summary = p
        target_idx = self.current_stage_idx
        if m_done:
            maybe_name = (m_done.group(1) or "").strip()
            rest = (m_done.group(2) or "").strip()
            matched_i = None
            if maybe_name:
                for i, s in enumerate(self.stages):
                    if s["name"].lower() == maybe_name.lower():
                        matched_i = i
                        break
            if matched_i is not None:
                target_idx = matched_i
                summary = rest or "done"
            else:
                summary = (maybe_name + " " + rest).strip() or "done"
        if 0 <= target_idx < len(self.stages):
            cur = self.stages[target_idx]
            cur["status"] = "done"
            cur["summary"] = summary[:160]
            self.handle_timer_tag(f"cancel stage_{cur['name']}")
            self._fire_stage_triggers("on_done", cur["name"])
        done_n = sum((1 for s in self.stages if s["status"] == "done"))
        nxt_idx = next((i for i, s in enumerate(self.stages) if s["status"] != "done"), None)
        if nxt_idx is not None:
            self.current_stage_idx = nxt_idx
            nxt = self.stages[nxt_idx]
            nxt["status"] = "active"
            after_nxt = (
                f"stage:{self.stages[nxt_idx + 1]['name']}"
                if nxt_idx + 1 < len(self.stages)
                else f"checkpoint:{nxt['name']}"
            )
            self.handle_timer_tag(
                f"start stage_{nxt['name']} budget={nxt['budget_s']}s on_expire={after_nxt}"
            )
            if nxt.get("action"):
                self._enqueue_order(
                    0.2, nxt["action"], source=f"stage_enter:{nxt['name']}", order_level=1
                )
            self._fire_stage_triggers("on_stage", nxt["name"])
            return (
                True,
                f"[STAGE PROGRESS {done_n}/{len(self.stages)} | NEXT ACTIVE: {nxt['name']} — {nxt['desc']} (target {nxt['budget_s']:.0f}s | task_active={self.active_s():.1f}s)]",
            )
        self.current_stage_idx = len(self.stages)
        return (
            True,
            f"[ALL STAGES COMPLETE {len(self.stages)}/{len(self.stages)} in {self.active_s():.1f}s — ready for final output or next plan!]",
        )

    def poll_due_actions(self) -> List[Dict[str, Any]]:
        """Return all newly due timed orders, auto-arming chained next-order & recurring follow-ups!"""
        now = time.monotonic()
        due: List[Dict[str, Any]] = []
        newly_armed: List[Dict[str, Any]] = []
        for act in list(self.scheduled_actions):
            if not act.get("fired") and now >= act["fire_at"]:
                act["fired"] = True
                act["fired_at_active_s"] = round(self.active_s(), 1)
                self.fired_actions.append(act)
                due.append(act)
                chain = act.get("chain") or []
                if chain:
                    nxt_d, nxt_a = chain[0]
                    nxt_rec = self._enqueue_order(
                        nxt_d,
                        nxt_a,
                        source=f"chain:{act['id']}",
                        order_chain=chain[1:],
                        order_level=int(act.get("order_level", 1)) + 1,
                    )
                    act["armed_next"] = f"{nxt_rec['id']} in {nxt_d:.0f}s -> {nxt_a[:45]}"
                    newly_armed.append(nxt_rec)
                if act.get("repeat_every_s", 0.0) > 0.0 and act.get("repeat_left", 0) > 0:
                    nxt_rec = self._enqueue_order(
                        act["repeat_every_s"],
                        act["action"],
                        source=act.get("source", "every"),
                        repeat_every_s=act["repeat_every_s"],
                        repeat_left=int(act["repeat_left"]) - 1,
                        order_level=int(act.get("order_level", 1)),
                    )
                    newly_armed.append(nxt_rec)
        for t in self.timers.values():
            if t["active"] and now >= t["deadline"]:
                t["active"] = False
                t["expired_fired"] = True
        return due

    def format_clock_beacon(self) -> str:
        """Compact ephemeral execution-clock status line showing active stage + next armed order (disappears next round)."""
        now = time.monotonic()
        parts = [f"active {int(round(self.active_s()))}s"]
        if 0 <= self.current_stage_idx < len(self.stages):
            cur = self.stages[self.current_stage_idx]
            parts.append(
                f"Stage {cur['name']} ({self.current_stage_idx + 1}/{len(self.stages)}): {cur['desc'][:42]}"
            )
        pend = [a for a in self.scheduled_actions if not a.get("fired")]
        if pend:
            nxt = min(pend, key=lambda x: x["fire_at"])
            rem = max(0.0, nxt["fire_at"] - now)
            ch_n = len(nxt.get("chain") or [])
            ch_s = f" (+{ch_n} chained)" if ch_n else ""
            parts.append(f"Next order: {nxt['id']} in {rem:.0f}s -> {nxt['action'][:40]}{ch_s}")
        if len(parts) <= 1:
            return ""
        return "[Execution Clock: " + " | ".join(parts) + "]"

    def snapshot(self) -> Dict[str, Any]:
        now = time.monotonic()
        return {
            "active_s": round(self.active_s(), 1),
            "active_timers": [
                {
                    "name": nm,
                    "elapsed_s": round(now - t["started_at"], 1),
                    "budget_s": t["budget_s"],
                    "on_expire": t["on_expire"],
                }
                for nm, t in self.timers.items()
                if t["active"]
            ],
            "pending_actions": [
                {
                    "id": a["id"],
                    "order_level": a.get("order_level", 1),
                    "in_s": round(max(0.0, a["fire_at"] - now), 1),
                    "action": a["action"],
                    "chained_after": len(a.get("chain") or []),
                }
                for a in self.scheduled_actions
                if not a.get("fired")
            ],
            "event_triggers": [
                {
                    "event": e["event"],
                    "stage": e["stage"],
                    "action": e["action"],
                    "fired": e["fired"],
                }
                for e in self.event_triggers
            ],
            "fired_count": len(self.fired_actions),
            "last_fired": self.fired_actions[-1]["action"] if self.fired_actions else "",
            "stages": [
                {
                    "name": s["name"],
                    "status": s["status"],
                    "budget_s": s["budget_s"],
                    "action": s.get("action", ""),
                }
                for s in self.stages
            ],
        }


def _calc_parts(expr):
    """Preserve digit strings for an independent decimal cross-check."""
    if type(expr)is not str or len(expr)>128:return None
    s=expr.strip()
    m=_SIMPLE_BINOP_RE.fullmatch(s)
    if m:return m.group(2),m.group(1),m.group(3)
    m=_SIMPLE_SQRT_RE.fullmatch(s)
    if m:return "sqrt",m.group(1),"0"
    return None


def _try_parse_calc3d_op(expr: str) -> Optional[Tuple[str, float, float]]:
    """Parse one bounded operation. Never evaluate a Python expression."""
    parts=_calc_parts(expr)
    if parts is None:return None
    op,x,y=parts
    x,y=float(x),float(y)
    if max(abs(x),abs(y))>1.e12 or op=="/"and abs(y)<=1.e-12:return None
    return op,x,y


_CODE_KW_RE = re.compile(
    "\\b(def|class|function|python|javascript|typescript|cuda|c\\+\\+|rust|golang|sql|regex|algorithm|refactor|debug|traceback|exception|compile|ast|parser|cache|lru|lfu|dijkstra|graph|dp|tree|heap|async|mutex|thread|kernel|endpoint|api|pytest|unittest|assert|implement|code|script|module)\\b|```|\\.(py|cu|cuh|cpp|hpp|ts|tsx|js|rs|go|java|sh)\\b",
    re.I,
)

_PLAN_KW_RE = re.compile(
    "\\b(plan|roadmap|architecture|design|directory|multi-file|package|milestone|workflow|strategy|structure|outline|blueprint|step[- ]by[- ]step|brainstorm|compare approaches)\\b",
    re.I,
)

_HARD_REASON_KW_RE = re.compile(
    "\\b(prove|proof|deduce|invariant|mislabeled|leap year|century|modulo|mod\\s+\\d|combinatorics|probability|expected value|ebitda|cogs|fifo|lifo|dscr|covenant|balance sheet|reconcile|depreciation|capex|double-entry|constraint|tie-break|lexicograph|count|how many|occurrences|exactly|verify|without tools|trace this)\\b",
    re.I,
)

_DEBUG_KW_RE = re.compile(
    "(traceback|stack\\s*trace|assertionerror|typeerror|keyerror|indexerror|valueerror|zerodivisionerror|recursionerror|syntaxerror|attributeerror|segfault|off-by-one|race condition|memory leak|infinite loop|failing test|regression|root cause|\\bdebug\\b|\\bdebugging\\b|\\bfix\\s+(?:the\\s+)?bug\\b|\\bwhy\\s+(?:does|is)\\s+this\\s+fail)",
    re.I,
)

_EXTREME_KW_RE = re.compile(
    "(extremely hard|unlimited thinking|deep think|take your time|formal proof|olympiad|recursive[- ]descent|compiler|interpreter|theorem|every edge case|fuzz test)",
    re.I,
)

_STITCH_KW_RE = re.compile(
    "(#\\s*FILE\\s*:|DO NOT modify|UNTOUCHED|backward compatib|stitch|merge\\s+both\\s+branches|diverged|half[- ]built|partially implemented|continue\\s+(?:and\\s+finish|our|this|the)\\s+.*?(?:project|file|module|code)|\\bturn\\s+[2-9]\\b|without\\s+modifying|without\\s+breaking|across\\s+(?:two|multiple|coupled)\\s+files|existing\\s+`?[A-Za-z0-9_./\\\\-]+\\.(?:py|ts|js|cpp|rs|go)`?|refactored\\s+file|multi-file)",
    re.I,
)

_SRC_FILE_RE = re.compile("\\b[A-Za-z0-9_./\\\\-]+\\.(?:py|cu|cuh|cpp|hpp|ts|tsx|js|rs|go|java)\\b")

_TOOL_WORKFLOW_RE = re.compile(
    "(<stages>|<stage>|<timer>|<check>|<sweep>|<pull>|<focus>|<ground>|<delegate>|<pool>|<swap_pool>|<return_pool>|/pool-mode|<web>|<see>|multi-level\\s+staged|timed\\s+self-action|autonomous\\s+.*timer|verify\\s+.*via\\s+`?<check>`?|connection\\s+lookup\\s+table|separated\\s+goal\\s+token\\s+pool|token\\s+pool\\s+swap|overseer)",
    re.I,
)

_EPHEMERAL_TIMER_LINE_RE = re.compile(
    r"(?m)^[ \t]*\[(?:Task Timer: active|Timed Action Fired @ active|Execution Clock: active) [^\]\r\n]*\][ \t]*(?:\r?\n|$)"
)


class EphemeralTaskTimer:
    """Monotonic task budgets with optional explicit or measured time scaling.

    A model identifier is metadata. Use from_timings for paired measurements
    from the same workload. Scale character limits independently. Yield advice
    remains opt-in. Only remove marked messages and complete system timer lines.
    """

    @classmethod
    def from_timings(cls, reference_seconds, current_seconds, **settings):
        """Use the median ratio on paired runs. Include both successful and slow runs."""
        from statistics import median
        left,right=list(reference_seconds),list(current_seconds)
        if len(left)!=len(right) or len(left)<3 or any(
                type(x) not in (int,float) or not math.isfinite(x) or x<=0 for x in left+right):
            raise ValueError("Supply at least three paired positive runtimes in seconds")
        if "seconds_scale" in settings:
            raise ValueError("Use measurements or an explicit time multiplier")
        ratios=[y/x for x,y in zip(left,right)]
        scale=median(ratios)
        result=cls(**settings,seconds_scale=scale)
        result.calibration={"pairs":len(ratios),"median_ratio":scale,
                            "median_absolute_deviation":median(abs(r-scale)for r in ratios)}
        return result

    MODE_BUDGETS: Dict[str, Tuple[float, float, float, int]] = {
        "PROJECT_STITCH": (42.0, 52.0, 95.0, 3800),
        "CODING": (55.0, 72.0, 120.0, 6400),
        "DEBUGGING": (65.0, 85.0, 140.0, 7500),
        "PLANNING": (50.0, 65.0, 110.0, 5600),
        "HARD_REASONING": (70.0, 90.0, 150.0, 8000),
        "EXTREME": (110.0, 145.0, 225.0, 14000),
        "SIMPLE": (25.0, 35.0, 60.0, 2400),
    }

    def __init__(
        self,
        mode: str = "CODING",
        is_extreme: bool = False,
        model_id: str = "",
        wants_tool_workflow: bool = False,
        enforce_cap: bool = False,
        *, seconds_scale=1.0, character_scale=1.0, budget=None,
    ):
        self.mode = mode
        self.is_extreme = bool(is_extreme)
        self.model_id = model_id or ""
        self.wants_tool_workflow = bool(wants_tool_workflow)
        self.enforce_cap = bool(enforce_cap)
        key = "EXTREME" if is_extreme and mode not in ("PROJECT_STITCH", "SIMPLE") else mode
        w, ts, sy, tc = self.MODE_BUDGETS.get(key, self.MODE_BUDGETS["CODING"])
        if self.wants_tool_workflow:
            w, ts, sy, tc = (120.0, 28.0, 185.0, 2600)
        if budget is not None:
            if not isinstance(budget,(list,tuple)) or len(budget)!=4:
                raise ValueError("Budget needs warning, slice, yield seconds and character count")
            w,ts,sy,tc=budget
        if (type(tc)is not int or tc<1 or any(type(x) not in (int,float)
                or not math.isfinite(x) or x<=0 for x in (w,ts,sy,seconds_scale,character_scale)) or sy<w):
            raise ValueError("Invalid timing or character budget")
        self.seconds_scale=float(seconds_scale)
        self.character_scale=float(character_scale)
        self.calibration=None
        self.soft_warn_s=w*self.seconds_scale
        self.think_slice_s=ts*self.seconds_scale
        self.soft_yield_s=sy*self.seconds_scale
        if not all(math.isfinite(x)and x>0 for x in (self.soft_warn_s,self.think_slice_s,self.soft_yield_s,tc*self.character_scale)):
            raise ValueError("Budget exceeds the measurable range")
        self.think_char_soft_cap=max(1,round(tc*self.character_scale))
        self.t_start = time.monotonic()
        self.beacons_emitted = 0
        self.beacons_expired = 0
        self.soft_yields = 0
        self.last_beacon = ""

    def elapsed_s(self) -> float:
        return max(0.0, time.monotonic() - self.t_start)

    def strip_expired_beacons(self, msgs: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], int]:
        """Keep genuine conversation text, including quoted instructions and example timer lines."""
        cleaned: List[Dict[str, Any]] = []
        removed = 0
        for m in msgs:
            if not isinstance(m, dict):
                cleaned.append(m)
                continue
            if m.get("_ephemeral_timer") is True and m.get("role") not in ("user","assistant"):
                removed += 1
                continue
            c = m.get("content")
            if m.get("role") in ("system","developer") and isinstance(c, str) and (
                "[Task Timer: active " in c
                or "[Timed Action Fired @ active " in c
                or "[Execution Clock: active " in c
            ):
                new_c, n_sub = _EPHEMERAL_TIMER_LINE_RE.subn("", c)
                if n_sub > 0:
                    removed += n_sub
                    if not new_c.strip():
                        continue
                    nm = dict(m)
                    nm["content"] = new_c
                    cleaned.append(nm)
                    continue
            cleaned.append(m)
        if removed > 0:
            self.beacons_expired += removed
        return (cleaned, removed)

    def format_beacon(self, round_idx: int, max_rounds: int, force_wrap: bool = False) -> str:
        el = int(round(self.elapsed_s()))
        if self.enforce_cap and (force_wrap or el >= self.soft_yield_s):
            msg = f"[Task Timer: active {el}s | round {round_idx + 1}/{max_rounds} — time budget reached; wrap up and output your complete final code/answer now]"
        elif self.enforce_cap and el >= self.soft_warn_s:
            msg = f"[Task Timer: active {el}s | round {round_idx + 1}/{max_rounds} — wrap up checks soon and emit your complete final output]"
        else:
            msg = f"[Task Timer: active {el}s | round {round_idx + 1}/{max_rounds}]"
        self.beacons_emitted += 1
        self.last_beacon = msg
        return msg

    def should_soft_yield_think(
        self, round_think_s: float, reason_chars: int, content_chars: int
    ) -> Tuple[bool, str]:
        """Check mid-stream whether `<think>` has crossed a soft cap (ONLY when enforce_cap=True)."""
        if not self.enforce_cap:
            return (False, "")
        if content_chars >= 48:
            return (False, "")
        el = self.elapsed_s()
        if el >= self.soft_yield_s:
            return (True, f"active_time={el:.0f}s >= soft_yield={self.soft_yield_s:.0f}s")
        if round_think_s >= self.think_slice_s and reason_chars >= 600:
            return (True, f"think_slice={round_think_s:.0f}s >= {self.think_slice_s:.0f}s")
        if reason_chars >= self.think_char_soft_cap and round_think_s >= 20.0:
            return (True, f"think_chars={reason_chars} >= {self.think_char_soft_cap}")
        return (False, "")

    def snapshot(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "active_s": round(self.elapsed_s(), 1),
            "soft_warn_s": self.soft_warn_s,
            "scale": self.seconds_scale,
            "character_limit": self.think_char_soft_cap,
            "calibration": self.calibration,
            "think_slice_s": self.think_slice_s,
            "soft_yield_s": self.soft_yield_s,
            "beacons_emitted": self.beacons_emitted,
            "beacons_expired": self.beacons_expired,
            "soft_yields": self.soft_yields,
            "last_beacon": self.last_beacon,
        }


class MetacogDopamineController:
    """Sub-millisecond metacognitive difficulty estimator + biologically grounded
    Anticipatory Dopamine Ramping (Howe/Berke) & TD Reward Prediction Error (Schultz):
      - Estimates task difficulty [0..1] and cognitive mode (SIMPLE / PLANNING / DEBUGGING / CODING / HARD_REASONING / EXTREME).
      - Adapts temperature dynamically by cognitive phase (creative ~0.65 during planning,
        surgical ~0.12 during debugging, ~0.15 during coding, ~0.20 during hard reasoning, +NE exploration on failure)
        while preserving caller-pinned `temperature == 0.0` determinism!
      - Dynamically scales thinking headroom (`recommended_max_tokens`, `max_rounds`, `max_prunes`, `goal_budget_steps`)
        up to true unlimited-thinking headroom (`16384–32768` tok, `28` rounds, `5` prunes, `256` budget steps) on EXTREME tasks!
      - Fires anticipatory DA cues BEFORE goal achievement (`<plan>`, Pass-1 OK, clean AST),
        ramps tonic DA steadily toward `[GOAL COMPLETE]` (`0.28 -> 0.90`) to sharpen GPU
        Top-6 WhiteMatter & 64-slot `W_notes`, and drops DA -> 0 + spikes NE on negative RPE!
    """

    def __init__(self, user_text: str = ""):
        self.profile = self.estimate_difficulty(user_text)
        self.mode: str = self.profile["mode"]
        self.active_phase: str = self.mode
        self.difficulty: float = float(self.profile["difficulty"])
        self.is_extreme: bool = bool(self.profile.get("is_extreme", False))
        self.wants_tool_workflow: bool = bool(_TOOL_WORKFLOW_RE.search(user_text or ""))
        self.gamma: float = 0.92
        self.value_est: float = 0.15 + 0.15 * (1.0 - self.difficulty)
        self.da_tonic: float = 0.2
        self.da_level: float = 0.2
        self.ne_level: float = 0.0
        self.last_rpe: float = 0.0
        self.plan_total: int = 0
        self.plan_done: int = 0

    @staticmethod
    def estimate_difficulty(text: str) -> Dict[str, Any]:
        t = (text or "").strip()
        n_chars = len(t)
        code_hits = len(_CODE_KW_RE.findall(t))
        plan_hits = len(_PLAN_KW_RE.findall(t))
        hard_hits = len(_HARD_REASON_KW_RE.findall(t))
        debug_hits = len(_DEBUG_KW_RE.findall(t))
        extreme_hits = len(_EXTREME_KW_RE.findall(t))
        stitch_hits = len(_STITCH_KW_RE.findall(t))
        distinct_files = len(set((f.lower() for f in _SRC_FILE_RE.findall(t))))
        num_hits = len(re.findall("\\b\\d+(?:\\.\\d+)?\\b", t))
        multi_req = len(re.findall("(?:^|\\n)\\s*(?:\\d+[.)]|[-*])\\s+", t))
        code_score = min(1.0, code_hits * 0.22 + (0.35 if "```" in t else 0.0))
        plan_score = min(1.0, plan_hits * 0.28 + (0.2 if multi_req >= 3 else 0.0))
        debug_score = min(
            1.0, debug_hits * 0.34 + (0.25 if "Traceback" in t or "Error:" in t else 0.0)
        )
        stitch_score = min(
            1.0,
            stitch_hits * 0.3
            + (
                0.35 if distinct_files >= 2 else 0.15 if distinct_files == 1 and "```" in t else 0.0
            ),
        )
        hard_score = min(
            1.0,
            hard_hits * 0.24
            + min(0.25, num_hits * 0.04)
            + min(0.2, multi_req * 0.06)
            + extreme_hits * 0.35,
        )
        len_score = min(0.65, n_chars / 2500.0)
        top_score = max(code_score, hard_score, plan_score, debug_score, stitch_score)
        difficulty = min(
            1.0,
            max(
                0.05,
                0.45 * top_score
                + 0.3 * (max(code_score, debug_score) + hard_score) * 0.5
                + 0.25 * len_score
                + 0.12 * min(1, extreme_hits),
            ),
        )
        has_explicit_debug = bool(
            re.search(
                "traceback|stack\\s*trace|\\bdebug\\b|\\bdebugging\\b|fix\\s+(?:the\\s+|all\\s+)?bug|failing\\s+test|broken\\s+python|infinite\\s+loop|off-by-one|race\\s+condition|memory\\s+leak",
                t,
                re.I,
            )
        )
        is_stitch = bool(stitch_score >= 0.42 and (not has_explicit_debug) and (extreme_hits == 0))
        is_extreme = bool(
            not is_stitch
            and (
                difficulty >= 0.78
                or extreme_hits >= 1
                or (debug_score >= 0.6 and code_score >= 0.5)
            )
        )
        if is_stitch:
            mode = "PROJECT_STITCH"
            temp, effort, budget = (0.12, "high", 96.0)
            rec_max_tok, max_rounds, max_prunes = (8192, 8, 2)
        elif debug_score >= 0.34:
            mode = "DEBUGGING"
            temp, effort, budget = (0.12, "high", 256.0 if is_extreme else 128.0)
            rec_max_tok, max_rounds, max_prunes = (
                16384 if is_extreme else 8192,
                28 if is_extreme else 20,
                5 if is_extreme else 4,
            )
        elif plan_score >= 0.45 and plan_score >= code_score:
            mode = "PLANNING"
            temp, effort, budget = (
                0.65,
                "high" if is_extreme else "medium",
                192.0 if is_extreme else 72.0,
            )
            rec_max_tok, max_rounds, max_prunes = (
                16384 if is_extreme else 6144,
                24 if is_extreme else 16,
                4 if is_extreme else 2,
            )
        elif code_score >= 0.35:
            mode = "CODING"
            temp, effort, budget = (0.15, "high", 256.0 if is_extreme else 112.0)
            rec_max_tok, max_rounds, max_prunes = (
                16384 if is_extreme else 8192,
                28 if is_extreme else 18,
                5 if is_extreme else 3,
            )
        elif hard_score >= 0.35 or difficulty >= 0.52 or is_extreme:
            mode = "EXTREME" if is_extreme else "HARD_REASONING"
            temp, effort, budget = (0.2, "high", 256.0 if is_extreme else 128.0)
            rec_max_tok, max_rounds, max_prunes = (
                16384 if is_extreme else 8192,
                28 if is_extreme else 18,
                5 if is_extreme else 3,
            )
        else:
            mode = "SIMPLE"
            temp, effort, budget = (0.45, "low", 36.0)
            rec_max_tok, max_rounds, max_prunes = (2048, 10, 2)
        return {
            "mode": mode,
            "difficulty": round(difficulty, 3),
            "is_extreme": is_extreme,
            "recommended_temp": temp,
            "recommended_effort": effort,
            "goal_budget_steps": budget,
            "recommended_max_tokens": rec_max_tok,
            "max_rounds": max_rounds,
            "max_prunes": max_prunes,
            "scores": {
                "code": round(code_score, 2),
                "debug": round(debug_score, 2),
                "stitch": round(stitch_score, 2),
                "plan": round(plan_score, 2),
                "hard": round(hard_score, 2),
            },
        }

    def phase_temperature(
        self, caller_temp: Optional[float], ne_boost: bool = False
    ) -> Optional[float]:
        """Compute phase-adaptive temperature without breaking caller-pinned greedy `temp == 0.0`."""
        if ne_boost:
            base = float(caller_temp) if caller_temp is not None else 0.0
            return max(base, 0.35)
        if caller_temp is not None and float(caller_temp) <= 0.01:
            return float(caller_temp)
        phase_map = {
            "PLANNING": 0.65,
            "PROJECT_STITCH": 0.12,
            "DEBUGGING": 0.12,
            "CODING": 0.15,
            "HARD_REASONING": 0.2,
            "EXTREME": 0.18,
            "SIMPLE": 0.45,
        }
        return phase_map.get(self.active_phase, self.profile["recommended_temp"])

    def on_plan_created(self, total_steps: int) -> Tuple[float, float]:
        """Anticipatory Cue Spike: fires BEFORE any step is completed once a clear plan forms!"""
        self.plan_total = max(1, int(total_steps))
        self.plan_done = 0
        v_next = 0.35
        rpe = 0.2 + self.gamma * v_next - self.value_est
        self.value_est = max(self.value_est, v_next)
        self.last_rpe = rpe
        self.da_tonic = 0.3
        self.da_level = max(0.35, min(0.7, 0.45 + 0.35 * max(0.0, rpe)))
        self.ne_level = 0.0
        if self.profile["scores"]["code"] >= 0.22:
            self.active_phase = "CODING"
        return (self.da_level, self.ne_level)

    def on_step_progress(self, done_steps: int, total_steps: int) -> Tuple[float, float]:
        """Tonic Dopamine Ramping (Howe/Berke): climbs steadily as goal completion approaches!"""
        self.plan_total = max(1, int(total_steps))
        self.plan_done = max(0, int(done_steps))
        progress = min(1.0, self.plan_done / float(self.plan_total))
        r_step = 0.35 if progress < 1.0 else 0.85
        rpe = r_step + self.gamma * progress - self.value_est
        self.value_est = max(self.value_est, min(0.95, 0.3 + 0.65 * progress))
        self.last_rpe = rpe
        self.da_tonic = 0.28 + 0.62 * progress
        self.da_level = min(1.0, self.da_tonic + 0.22 * max(0.0, rpe))
        self.ne_level = 0.0
        return (self.da_level, self.ne_level)

    def on_tool_outcome(self, ok: bool, is_pass1_ok: bool = False) -> Tuple[float, float]:
        """TD-RPE update on Pass-1 anticipatory check, verified 2/2 result, or unexpected failure."""
        if is_pass1_ok:
            rpe = 0.15 + self.gamma * min(0.95, self.value_est + 0.15) - self.value_est
            self.last_rpe = rpe
            self.da_level = max(self.da_tonic, min(0.75, 0.5 + 0.3 * max(0.0, rpe)))
            self.ne_level = 0.0
            return (self.da_level, self.ne_level)
        if ok:
            rpe = 1.0 - self.value_est
            self.value_est = min(0.95, self.value_est + 0.18)
            self.last_rpe = rpe
            self.da_level = min(1.0, max(self.da_tonic, 0.4) + 0.55 * max(0.0, rpe))
            self.ne_level = 0.0
            return (self.da_level, self.ne_level)
        rpe = 0.0 - self.value_est
        self.value_est = max(0.1, self.value_est - 0.15)
        self.last_rpe = rpe
        self.da_level = 0.0
        self.ne_level = min(1.0, 0.65 + 0.45 * abs(rpe))
        return (self.da_level, self.ne_level)

    def adaptive_format_directive(self) -> str:
        """Return a razor-sharp Adaptive Mixed-Thinking format directive tailored to cognitive mode & difficulty.
        Returns empty string for SIMPLE prompts (zero overhead!)."""
        if self.mode == "SIMPLE":
            return ""
        if self.wants_tool_workflow:
            return "[Adaptive Format: STAGED, TIMED & DRAG CODE-GRAPH WORKFLOW] 1) Keep initial <think> ultra-short (<=6 lines) and IMMEDIATELY emit your first requested in-loop tool tag (`<ground>`, `<sweep>`, `<pull>`, `<stages>`, `<timer>`, `<note>`, or `<check>`) — NEVER solve the whole task inside <think> before calling tools! 2) On large repos, run `<sweep>` first to inspect connected domains/callers, `<pull>` ONLY the exact needed files/symbols, then `<focus>goal=... | keep=f1,f2 | plan=...</focus>` to clear exploratory tokens while keeping your 5W Grounding Anchor + target code! 3) Once verified, emit complete fenced ```python block(s) with `# FILE: <path>` and any requested `FINAL_...` line."
        if self.mode == "PROJECT_STITCH":
            return "[Adaptive Format: PROJECT STITCH & CONTINUATION] 1) Keep <think> concise (<=15 bullets): list ONLY untouched imports, exact class/method signatures, exception names, backward-compat defaults, and tricky edge cases. NEVER draft full code files inside <think> before writing your answer! 2) For 3+ coupled files or tricky cross-file logic, you may use ONE fast `<check># FILE: ... # TEST: ...</check>` call to run your virtual multi-file project in-loop before finalizing (skip `<py>` for multi-file/os/sys code). 3) Emit EVERY requested target file complete and runnable in its own ```python block starting with `# FILE: <path>` — preserve ALL existing/prior-turn methods with zero `# ...` placeholders."
        if self.is_extreme and self.mode == "DEBUGGING":
            return "[Adaptive Mixed-Thinking: EXTREME DEBUGGING] 1) Isolate exact root cause in <=2 lines. 2) Verify with ONE concise <check> (multi-file/stdlib) or <test>/<py>+<exec> block testing 4-6 sharp edge cases (NEVER write long PRNG fuzzers inside thoughts). 3) If a test fails, emit <prune>what failed & why</prune> and pivot cleanly. 4) Emit clean, complete fenced ```python block(s) (with `# FILE: <path>` for multi-file projects)."
        if self.mode == "DEBUGGING":
            return "[Adaptive Format: DEBUGGING] 1) State exact root cause in <=2 sentences. 2) Run ONE concise <check>/<test>/<py> verification on the failing edge cases (and honor any requested <stages>/<timer>/<note> tools). 3) Emit clean, complete fenced ```python block(s) (with `# FILE: <path>` when files are named)."
        if self.mode == "PLANNING":
            return "[Adaptive Mixed-Thinking: PLAN -> EXECUTE] Phase 1 (Divergent): weigh tradeoffs briefly and lock a crisp <plan>step1; step2; ...</plan>. Phase 2 (Convergent): switch to surgical precision, verify each <step>k: ...</step> with exact tools, and finish cleanly."
        if self.is_extreme:
            return "[Adaptive Mixed-Thinking: EXTREME] Switch cleanly between divergent strategy (<plan>), exact verification (<py>+<exec>/<calc>/<solve>/<count>), and <prune> on dead-ends. Avoid giant mental fuzzers; test sharp edge cases, verify, then emit crisp final output."
        if self.mode == "CODING":
            return "[Adaptive Format: CODING] 1) State key invariants & edge cases concisely. 2) Write clean code and verify tricky edge cases via short <py>+<exec> if helpful. 3) Emit ONE complete ```python``` block."
        return "[Adaptive Format: HARD-REASONING] 1) State key invariant/trap first. 2) Use exact tools unless tools are forbidden; anchor intermediate results in <note>. 3) Emit <prune>why</prune> immediately if a line of thought stalls."

    def on_code_phase_entered(self) -> None:
        self.active_phase = "CODING"

    def on_spiral_or_prune(self) -> Tuple[float, float]:
        self.last_rpe = -self.value_est
        self.value_est = max(0.1, self.value_est - 0.2)
        self.da_level = 0.0
        self.ne_level = 1.0
        return (self.da_level, self.ne_level)


def detect_thought_divergence(
    text: str, elapsed_s: float = 0.0, pass01_cos: float = 0.0
) -> Dict[str, Any]:
    """Thought-Divergence Microscope: pinpoints WHERE (char_idx / approx_tok) and WHY
    a thinking trajectory drifted off-course using token patterns + wall-clock timing!
    Used both for live divergence diagnostics and prefix-matched Surgical Fork DPO."""
    s = text or ""
    m_fuzz = re.search(
        "(_seed\\s*=|def\\s+rnd\\s*\\(|fuzz\\s+vs|random\\.seed\\s*\\(|for\\s+_\\s+in\\s+range\\(\\s*(?:50|100|200|500|1000))",
        s,
        re.I,
    )
    if m_fuzz:
        idx = m_fuzz.start()
        return {
            "diverged": True,
            "kind": "over_fuzzing",
            "char_idx": idx,
            "approx_tok": max(1, idx // 4),
            "timing_s": round(elapsed_s, 1),
            "trigger": m_fuzz.group(0)[:48],
            "prefix_before_div": s[max(0, idx - 240) : idx],
        }
    m_rep = re.search("(\\b\\w{2,14}[!?.,]?\\s+)\\1{3,}", s, re.I)
    if m_rep:
        idx = m_rep.start()
        return {
            "diverged": True,
            "kind": "repetition_stutter",
            "char_idx": idx,
            "approx_tok": max(1, idx // 4),
            "timing_s": round(elapsed_s, 1),
            "trigger": m_rep.group(0)[:48],
            "prefix_before_div": s[max(0, idx - 240) : idx],
        }
    if len(s) > 6000 and (not re.search("<(py|exec|calc|count|plan|step|prune)>", s, re.I)):
        idx = 4000
        return {
            "diverged": True,
            "kind": "unverified_ramble",
            "char_idx": idx,
            "approx_tok": idx // 4,
            "timing_s": round(elapsed_s, 1),
            "trigger": f"len={len(s)} without tool/plan checkpoint",
            "prefix_before_div": s[idx - 240 : idx],
        }
    if elapsed_s > 180.0 and pass01_cos > 0.96 and (len(s) > 2500):
        idx = len(s) // 2
        return {
            "diverged": True,
            "kind": "timing_stall",
            "char_idx": idx,
            "approx_tok": idx // 4,
            "timing_s": round(elapsed_s, 1),
            "trigger": f"elapsed={elapsed_s:.1f}s cos={pass01_cos:.3f}",
            "prefix_before_div": s[max(0, idx - 240) : idx],
        }
    return {
        "diverged": False,
        "kind": "clean",
        "char_idx": -1,
        "approx_tok": 0,
        "timing_s": round(elapsed_s, 1),
        "trigger": "",
        "prefix_before_div": "",
    }
