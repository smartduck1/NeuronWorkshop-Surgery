"""Check which predictions and edit effects survive a change of native build and hardware."""
from __future__ import annotations
from workshop_core.common import loads,name_ok
from .lineage import active_edges
from workshop_lab.evidence.equivalence import equivalent
from workshop_lab.evidence.verdict import read
from workshop_lab.evidence.verdict import require

def stop_reason(row):
    """Support modern structured stop reasons and earlier native DONE records."""
    if "stop"in row:return name_ok(row["stop"])
    parts=row.get("done","").split()
    require(len(parts)>=6 and parts[0]=="DONE"and parts[5]in ("stop","length"),"Missing stop reason")
    return parts[5]


def compare_runs(left,right,cases):
    require(cases and len({c["id"]for c in cases})==len(cases),"Unmatched case IDs")
    a, b = [read(f / 'config.json') for f in (left, right)]
    require(a['engine'] != b['engine'] and dict(a, engine=b['engine']) == b, 'unmatched cross-runtime profiles')
    records = [[loads(line) for line in (p / 'raw.jsonl').read_bytes().splitlines()] for p in (left, right)]
    result = dict(engines=[a["engine"],b["engine"]],n=len(cases), same_tokens=0, same_text=0, grade_changes=0, changes=[])
    for c, l, r in zip(cases, *records, strict=True):
        require(c['id'] == l['id'] == r['id'], 'cross-runtime order changed')
        result['same_tokens'] += int(l['ids'] == r['ids'])
        result['same_text'] += int(l['answer'] == r['answer'])
        x, y = [equivalent(c, t['answer'], stop_reason(t))[0] for t in (l, r)]
        if x != y:
            result['grade_changes'] += 1
            result['changes'].append(dict(id=c['id'], left=l['answer'], right=r['answer'], grades=[int(x), int(y)]))
    return result

def directions(win, linux):
    a, b = [{r['id']: r for r in rows} for rows in (win, linux)]
    require(a.keys() == b.keys() and len(a) == len(win) == len(linux), 'missing or duplicate item in portability analysis')
    groups = {'fixed': [], 'lost': [], 'disagreement': [], 'unstable': []}
    for k, l in a.items():
        r = b[k]
        require((l['prompt'], l['expected'], l['split']) == (r['prompt'], r['expected'], r['split']), 'changed target')
        if l['split'] != 'fresh':
            continue
        if 'unstable' in (l['change'], r['change']):
            groups['unstable'].append(k)
        elif l['change'] != r['change']:
            groups['disagreement'].append(k)
        elif l['change'] in ('fixed', 'lost'):
            groups[l['change']].append(k)
    return groups

def portable_edges(windows, linux):
    w = {r['id']: r['values'] for r in windows['cases']}
    l = {r['id']: r['values'] for r in linux['cases']}
    require(w and w.keys()==l.keys() and len(w)==len(windows["cases"])==len(linux["cases"]),"panel mismatch")
    width=max(len(v)for v in w.values())
    require(width>=2 and not width&(width-1),"Choose a binary mask grid")
    use=set(windows.get("present",range(width)))&set(linux.get("present",range(width)))
    require(use and all(len(row)==width and all(row[j]in (0,1)for j in use)for row in (*w.values(),*l.values())),
            "Invalid cross-platform coverage")
    out=[]
    for before,after in active_edges(width.bit_length()-1,present=use):
            i,j=int(before),int(after)
            x = {k: (w[k][j] - w[k][i], l[k][j] - l[k][i]) for k in w}
            out.append(dict(start=i, end=j, gains=[k for k, v in x.items() if v == (1, 1)], losses=[k for k, v in x.items() if v == (-1, -1)], opposite=[k for k, (a, b) in x.items() if a * b < 0], one_only=[k for k, (a, b) in x.items() if bool(a) != bool(b)]))
    return out

__all__ = ['stop_reason','compare_runs', 'directions', 'portable_edges']
