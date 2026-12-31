"""Parse result spans and grade closed-answer tasks locally."""

from __future__ import annotations



import re





from typing import Any, Dict


TOOL_SYSTEM_PROMPT = "Give a short answer. Record the final answer on the last line."

TOOL_TAG_NAMES = (
    "calc",
    "solve",
    "py",
    "sim",
    "modexp",
    "gcd",
    "frac",
    "linalg",
    "3d",
    "sat",
    "bayes",
    "date",
    "bool",
    "swap",
)

TOOL_CLOSE_TAGS = tuple((f"</{t}>" for t in TOOL_TAG_NAMES))

_ANY_OPEN_TAG = (
    "<(?:calc|solve|py|sim|modexp|gcd|frac|linalg|3d|sat|bayes|date|bool|swap|note|result)>"
)

TOOL_TAG_RE = re.compile(
    f"<(calc|solve|py|sim|modexp|gcd|frac|linalg|3d|sat|bayes|date|bool|swap)>((?:(?!{_ANY_OPEN_TAG}).)*?)</\\1>",
    re.IGNORECASE | re.DOTALL,
)

NOTE_SPAN_RE = re.compile("<note>.*?</note>", re.IGNORECASE | re.DOTALL)


def _strip_note_spans(text: str) -> str:
    """Remove `<note>...</note>` spans before scanning for executable tool tags so mentioning
    a tool tag inside a thought note never triggers a premature/false tool execution!
    """
    return NOTE_SPAN_RE.sub("", text)


def _extract_final(text: str) -> str:
    m = re.findall("FINAL\\s*:\\s*([^\\n]+)", text, flags=re.I)
    if m:
        return m[-1].strip()
    mb = re.findall("\\\\boxed\\{([^}]+)\\}", text)
    if mb:
        return mb[-1].strip()
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    return lines[-1] if lines else ""


def _norm_math(s: str) -> str:
    s = s.strip().replace("$", "").replace(",", "").replace(" ", "")
    s = re.sub("^\\\\boxed\\{(.*)\\}$", "\\1", s)
    return s.rstrip(".")


def grade_answer(item: Dict[str, Any], raw_output: str) -> bool:
    """Check complete final answers only. Function checks use the bounded interpreter."""
    et=item["eval_type"]
    if et in ("humaneval","function"):
        from .code_checks import live_grade
        if not item.get("examples"):
            raise ValueError("Supply structured function examples. Raw test scripts are never executed.")
        return live_grade(item,raw_output)["ok"] is True
    fin=_extract_final(raw_output).strip()
    exp=str(item["expected"]).strip()
    if not fin or not exp:
        return False
    if et=="math_int":
        valid=r"[+-]?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)"
        return bool(re.fullmatch(valid,fin) and re.fullmatch(valid,exp)
                    and int(fin.replace(",",""))==int(exp.replace(",","")))
    if et=="math_str":
        from workshop_core.evaluation import _grade
        if fin==exp:
            return True
        if not re.fullmatch(r"[+-]?[0-9]+(?:\.[0-9]+)?",exp):
            return False
        return _grade(dict(grade="numeric",accept=[float(exp)],tolerance=item.get("tolerance",0)),fin)[0]
    if et in ("mcq","bbh"):
        return fin.strip("().").strip().casefold()==exp.strip("().").strip().casefold()
    raise ValueError("Unknown answer policy")


def _public_text(raw):
    """Skip complete or unfinished note sections before interpreting a request."""
    if type(raw)is not str or len(raw)>65536:raise ValueError("Expected a bounded text response")
    parts=[]
    start=depth=0
    for m in re.finditer(r"</?note>",raw,re.I):
        if depth==0:parts.append(raw[start:m.start()])
        if m.group().startswith("</"):
            if not depth:raise ValueError("Unmatched note terminator")
            depth-=1
        else:depth+=1
        start=m.end()
    if not depth:parts.append(raw[start:])
    return "\n".join(parts).strip()


class ToolTagStoppingCriteria:
    """Stop each generated row after one explicit diagnostic request.

    Use a tokenizer that decodes token IDs. Prompt tokens and note spans are
    ignored. Use return_mask=True for a batch-shaped PyTorch stopping mask.
    """
    def __init__(self,tokenizer,prompt_length=0,*,allowed=("calc",),return_mask=True):
        from workshop_core.common import as_int,require
        self.tokenizer=tokenizer
        self.prefix=as_int(prompt_length,"prompt length")
        self.allowed=frozenset(allowed)
        self.mask=return_mask
        require(self.allowed and self.allowed<=set(TOOL_TAG_NAMES)-{"py"},"Unknown diagnostic")
    def __call__(self,input_ids,scores=None,**kwargs):
        checks=[]
        for row in input_ids:
            ids=row[self.prefix:]
            if hasattr(ids,"tolist"):ids=ids.tolist()
            text=self.tokenizer.decode(ids,skip_special_tokens=True)
            try:m=TOOL_TAG_RE.fullmatch(_public_text(text))
            except ValueError:m=None
            checks.append(bool(m and m.group(1).lower() in self.allowed))
        if self.mask and hasattr(input_ids,"device"):
            import torch
            return torch.tensor(checks,dtype=torch.bool,device=input_ids.device)
        return bool(checks) and all(checks)


def execute_motherboard_tag(tag,payload,*,processor=None):
    """Return one verified observation. Enable additional diagnostics with explicit registered handlers."""
    from workshop_core.port import WspInlineCoProcessor
    from workshop_core.common import require
    allowed=set(TOOL_TAG_NAMES)-{"py"}
    require(tag in allowed,"Only named numerical diagnostics are supported")
    p=processor or WspInlineCoProcessor()
    observation=p.execute_tag(tag,payload,strict_two_pass=True)
    require(observation["verified"]is True,"Unverified diagnostic")
    return observation


def load_frontier_benchmarks(panel=None,**settings):
    """Open a user's panel or generate seeded cases with independent hidden checks."""
    from .wsp_bench import challenge
    from workshop_core.evaluation import panel_spec
    if panel is not None and settings:raise ValueError("Choose a saved panel or generation settings")
    return (panel_spec(panel)if panel is not None else challenge(**settings))["cases"]


def run_autonomous_problem(item,propose,*,repeats=3,rounds=4,processor=None,allowed=()):
    """Measure one case through independent resets, optional verified probes and a final answer.

    propose(request) returns {"answer": ..., "stop": "stop" | "length" | "unknown"}.
    request holds input, repeat, round and prior observations for this repeat.
    No hidden solution or test values are sent. Intermediate notes are discarded.
    Executable code is never run. This diagnostic cannot approve a model bake.
    """
    from workshop_core.common import as_int,canonical,keys,loads,require,digest
    from workshop_core.evaluation import panel_spec,_grade
    as_int(repeats,"repeats",2,128)
    as_int(rounds,"rounds",1,64)
    row=panel_spec({"cases":[item]})["cases"][0]
    allowed=set(allowed)
    require(allowed<=set(TOOL_TAG_NAMES)-{"py"},"Use a supported diagnostic")
    history=[]
    for repeat in range(repeats):
        observations=[]
        asked=set()
        answer=None
        ok=checks=None
        reason="round limit"
        for turn in range(rounds):
            request=dict(input=row["input"],repeat=repeat,round=turn,observations=observations)
            reply=loads(canonical(propose(loads(canonical(request)))))
            keys(reply,["answer","stop"])
            require(reply["stop"]in ("stop","length","unknown"),"Expected an explicit completion reason")
            if reply["stop"]!="stop":
                reason=reply["stop"]
                break
            value=reply["answer"]
            if type(value)is str:
                value=_public_text(value)
                if not value:
                    reason="empty"
                    break
                match=TOOL_TAG_RE.fullmatch(value)
                if match:
                    tag,body=match[1].lower(),match[2]
                    if tag not in allowed:
                        reason="unavailable diagnostic"
                        break
                    key=(tag,body.strip())
                    if key in asked:
                        reason="repeated diagnostic"
                        break
                    asked.add(key)
                    observations.append(execute_motherboard_tag(tag,body,processor=processor))
                    continue
            require(value is not None,"Missing final answer")
            answer=value
            ok,checks=_grade(row,value)
            reason="answer"
            break
        history.append(dict(repeat=repeat,answer=answer,ok=ok,checks=checks,reason=reason,
                            observations=observations))
    complete=[r for r in history if r["ok"]is not None]
    return dict(id=row["id"],repeats=repeats,complete=len(complete),passed=sum(r["ok"]for r in complete),
                retained=len(complete)==repeats and all(r["ok"]for r in complete),
                distinct=len({digest(r["answer"])for r in complete}),
                assisted=any(r["observations"]for r in history),trials=history)
