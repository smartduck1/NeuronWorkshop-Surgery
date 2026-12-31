"""Flag unusually slow prompt processing on matched requests, independently of answer correctness."""
from __future__ import annotations
import math
from collections import defaultdict
from statistics import median
from workshop_lab.evidence.verdict import require

def summarize(records, factor=3.0, floor_ms=1000.0):
    require(factor > 1 and math.isfinite(factor) and math.isfinite(floor_ms) and (floor_ms >= 0), 'invalid limits')
    by_question = defaultdict(list)
    seen=set()
    for r in records:
        require(math.isfinite(r["prompt_ms"])and math.isfinite(r["wall_s"]) and min(r["prompt_ms"],r["wall_s"])>=0,"invalid time")
        signature=tuple(r[k]for k in ("study","engine","run","id","tokens"))
        require(signature not in seen,"duplicate measurement")
        seen.add(signature)
        key = (r['study'], r['engine'], r['id'], r['tokens'])
        by_question[key].append(r)
    alerts = []
    for (study, engine, question, tokens), group in by_question.items():
        if len(group) < 3:
            continue
        for row in group:
            others = [v['prompt_ms'] for v in group if v['run'] != row['run']]
            if len(others) < 2:
                continue
            reference = median(others)
            if row['prompt_ms'] >= factor * reference and row['prompt_ms'] - reference >= floor_ms:
                alerts.append(dict(study=study, run=row['run'], id=question, prompt_ms=row['prompt_ms'], reference_ms=reference, factor=round(row['prompt_ms'] / max(0.05, reference), 2), wall_s=row['wall_s']))
    alerts.sort(key=lambda x: -x['factor'])
    return dict(rows=len(records), factor=factor, floor_ms=floor_ms, alerts=alerts, flagged_runs=sorted(set((x['run'] for x in alerts))), note='Peer median excludes the tested run. Use the alerts to investigate delays. No scores are changed. Shared-machine timings cannot establish a speedup.')

__all__ = ['summarize']
