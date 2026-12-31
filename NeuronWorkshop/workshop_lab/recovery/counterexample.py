"""Build the smallest practical recheck panel that exposes observed regressions.

The greedy cover is an audit shortcut. Always evaluate the full independent
panel before making a deployment decision.
"""
from .search import rank


def vulnerable(data,**options):
    rows=rank(data,**options)
    return {r["name"]:sorted(set(r["lost"]+r["missing"])) for r in rows if r["lost"]or r["missing"]}


def design(data,**options):
    failed=vulnerable(data,**options)
    cases=sorted(set().union(*(set(v)for v in failed.values())))
    return {k:sorted(m for m,v in failed.items()if k in v)for k in cases}


def choose(data,limit=None,**options):
    if limit is not None and (type(limit)is not int or limit<=0):
        raise ValueError("Invalid witness count")
    coverage=design(data,**options)
    remaining=set().union(*(set(v)for v in coverage.values()))
    panel=[]
    while remaining and (limit is None or len(panel)<limit):
        k=min(coverage,key=lambda k:(-len(remaining&set(coverage[k])),k))
        covered=sorted(remaining&set(coverage.pop(k)))
        panel.append(dict(case=k,witnesses=covered))
        remaining.difference_update(covered)
    return dict(panel=panel,uncovered=sorted(remaining),complete=not remaining)


def score(plan,answers):
    keys=[v['case']for v in plan["panel"]]
    if not set(keys)<=answers.keys()or any(answers[k]not in (True,False)for k in keys):
        raise ValueError("Missing or ungraded witnesses")
    return dict(failed=[k for k in keys if not answers[k]],checked=len(keys),deployment=False)


__all__=["vulnerable","design","choose","score"]
