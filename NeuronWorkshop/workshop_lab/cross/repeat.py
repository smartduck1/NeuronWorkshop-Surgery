"""Grade paired free generations, isolate unstable cases, and trace a two-factor WSP experiment."""
from __future__ import annotations
import json
import re
import unicodedata
from workshop_lab.cross.history import grade

def score_input(case, result):
    """Count only finished answers. Require whole numeric answers and exact integer lists."""
    from workshop_lab.evidence.portability import stop_reason
    if "done"in result:
        finish=result["done"].split()
        if len(finish)<6 or finish[0]!="DONE"or int(finish[1])!=len(result["ids"])or finish[5]!=stop_reason(result):
            raise ValueError("Bad end record")
    if stop_reason(result)!="stop":
        return '[incomplete]'
    s = unicodedata.normalize('NFKC', result['answer']).strip()
    fenced = re.fullmatch('\\x60{3}(?:json|text)?\\s*([\\s\\S]*?)\\s*\\x60{3}', s, flags=re.I)
    if fenced:
        s = fenced[1]
    s = re.sub('\\*\\*([^*]+)\\*\\*', '\\1', s).strip().strip(chr(96)).strip()
    if case['kind'] == 'array':
        try:
            v = json.loads(s)
        except (ValueError, RecursionError):
            return '[invalid array] ' + s
        if not isinstance(v, list) or any((type(i) != int for i in v)):
            return '[invalid array] ' + s
        return json.dumps(v, separators=(',', ':'))
    if case['kind'] == 'number':
        boxed = re.fullmatch('\\\\\\[\\s*\\\\boxed\\{([+-]?\\d+)\\}\\s*\\\\\\]', s)
        envelope = re.fullmatch('\\{\\s*"(?:answer|content|result)"\\s*:\\s*("[+-]?\\d+"|[+-]?\\d+)\\s*\\}', s)
        if boxed or envelope:
            s = (boxed or envelope)[1].strip('"')
        if not re.fullmatch('[+-]?\\d+(?:\\.\\d+)?\\.?', s):
            return '[invalid number] ' + s
        return s.removesuffix('.')
    return s.strip(' "\'').rstrip(' .!?,"\'')

def spec(row):
    """Convert an explicit answer specification. Names carry no hidden grading policy."""
    key=row["id"]
    source=row["group"]
    r=dict(id=key,group=row.get("family",source),source=source,stimulus=row["prompt"])
    target=row["expected"]
    if row["kind"]=="number":
        r.update(number=target,tolerance=row.get("tolerance",0))
    elif row["kind"]=="array":
        if type(target)is not list or any(type(i)is not int for i in target):raise ValueError("Use an integer list")
        r["accept"]=[json.dumps(target,separators=(",",":"))]
    else:
        r["accept"]=[target]if type(target)is str else list(target)
        r["exact"]=row.get("exact",False)
    grade(r,"")
    return r


def stable_effect(cases, before, after):
    if len(before)!=len(after)or any(set(t)!=set(cases)for book in (before,after)for t in book):raise ValueError('Unmatched repeats')
    if min(len(before), len(after)) < 2:
        raise ValueError('Repeat both endpoints')
    out = {k: [] for k in ('fixed', 'lost', 'unstable', 'stable_correct', 'stable_wrong', 'same_config_rewrites')}
    for k, c in cases.items():
        a, b = ({grade(c, t[k]) for t in rows} for rows in (before, after))
        if len(a) != 1 or len(b) != 1:
            out['unstable'].append(k)
            continue
        good1, good2 = (next(iter(a)), next(iter(b)))
        if good1 != good2:
            out['fixed' if good2 else 'lost'].append(k)
        else:
            out['stable_correct' if good2 else 'stable_wrong'].append(k)
        if any((len({t[k] for t in rows}) > 1 for rows in (before, after))):
            out['same_config_rewrites'].append(k)
    return out

__all__ = ['score_input', 'spec', 'stable_effect']
