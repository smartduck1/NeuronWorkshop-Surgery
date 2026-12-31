"""Paired independent model evaluation. Compare outcomes even when tokenizers or architectures differ.

Use compare(left_path, right_path, panel, left_runner, right_runner). Each side
receives a verified temporary copy, run repeatedly with the same inputs. No
cross-tokenizer token attribution is attempted. Only lineage-aware Project
evidence can approve a Workshop bake.
"""
from __future__ import annotations
from pathlib import Path
import tempfile

from workshop_core.criteria import profile
from workshop_core.archive import ArchiveProject
from workshop_core.common import canonical,digest,name_ok,require
from workshop_core.evaluation import observe,panel_spec,_rows
from workshop_core.resident import checkout


def run_arm(path,panel,runner,*,scratch=None):
    """Run one native artifact without letting a writer touch the original."""
    panel=panel_spec(panel)
    with tempfile.TemporaryDirectory(prefix="workshop-arm-",dir=scratch)as work:
        archive=ArchiveProject(path,Path(work)/"history")
        ident=name_ok(runner.identity)
        with checkout(archive,scratch=scratch)as copy:
            raw=observe(copy,runner,panel)
        require(runner.identity==ident,"Runtime identity changed")
        return dict(artifact=archive.base_id,runtime=ident,panel=digest(panel),runs=raw)


def _verdict(group):
    checks=[v["ok"]for v in group]
    bits=[v.get("checks",[])for v in group]
    answers={v["answer"]for v in group}
    stable=all(value is True for value in checks)
    review=(None in checks or any(value!=bits[0]for value in bits[1:])or
            any(v["prompt_ids"]!=group[0]["prompt_ids"]for v in group[1:])or
            not stable and (len(answers)!=1 or len(set(checks))>1))
    return dict(all=stable,any=any(value is True for value in checks),review=review,
                answers=sorted(answers),checks=bits)


def collect(panel,left,right):
    """Regrade matching observations and protect every old subcase that ever passed."""
    spec=panel_spec(panel)
    passes=[(b,r)for b in spec["batches"]for r in range(spec["repeats"])]
    def observations(record):
        require(record["panel"]==digest(spec)and len(record["runs"])==len(passes),"Mismatched test inputs")
        return [_rows(spec,record["runtime"],b,r,run)for (b,r),run in zip(passes,record["runs"])]
    prior,current=observations(left),observations(right)
    results=[]
    for case in spec["cases"]:
        key=case["id"]
        trials=[[v[key]for v in arm] for arm in (prior,current)]
        a,b=map(_verdict,trials)
        quality=profile(case,trials,["original","candidate"]) if "error" in trials[0][0] else None
        review=a["review"]or b["review"]
        lost=[i for i in range(len(a["checks"][0])) if
              (i in case.get("protect_checks",())or any(v[i]is True for v in a["checks"]))and
              not all(v[i]is True for v in b["checks"])]
        required=a["any"] or case.get("protect",False)
        loss=bool(required and not b["all"] or lost or (quality and quality["blocked"]))
        results.append(dict(id=key,group=case.get("group","overall"),before=a["all"],after=b["all"],
                     gain=not review and not loss and b["all"] and (not a["any"] or bool(quality and quality["gain"])),
                     loss=loss,
                     review=review,rewrite=a["all"]and b["all"]and set(a["answers"])!=set(b["answers"]),
                     subcase_losses=lost,original=a["answers"],candidate=b["answers"]))
        if quality is not None:results[-1]["quality"]=quality
    def take(label):return [v["id"]for v in results if v[label]]
    return dict(type="workshop.native-ab.v1",eligible=False,panel=digest(spec),
                left=digest(left),right=digest(right),passes=len(passes),questions=len(results),
                baseline=len(take("before")),candidate=len(take("after")),gains=take("gain"),
                losses=take("loss"),review=take("review"),rewrites=take("rewrite"),cases=results)


def compare(left,right,panel,runner,other=None,*,scratch=None):
    """Observe both arms and retain enough evidence to independently repeat the grade."""
    spec=panel_spec(panel)
    a=run_arm(left,spec,runner,scratch=scratch)
    b=run_arm(right,spec,runner if other is None else other,scratch=scratch)
    return dict(panel=spec,left=a,right=b,summary=collect(spec,a,b))
