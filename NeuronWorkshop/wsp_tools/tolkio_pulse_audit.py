"""Audit recognition scores across sources, conditions and repeated inference passes.

Use compute_roc_auc on development data to inspect separation, then measure
actual word or character errors and the response at the intended cutoff.
Choose cutoffs before running a final test.
"""
from __future__ import annotations
import numpy as np
from workshop_core.common import require,number,canonical,loads
from workshop_core.edits import numeric
from workshop_core.evaluation import evaluate,panel_spec
from workshop_core.partition import clusters


def compute_roc_auc(positive,negative):
    """Fraction of positive/negative score pairs in the right order, counting ties as half."""
    pos=numeric(positive,np.float64)
    neg=np.sort(numeric(negative,np.float64))
    require(pos.ndim==neg.ndim==1,"Supply two nonempty vectors")
    lo=np.searchsorted(neg,pos,side="left")
    hi=np.searchsorted(neg,pos,side="right")
    return float((.5*lo+.5*hi).mean()/len(neg))


def eval_punct_split(positive,negative,cutoff):
    """Audit a declared threshold. Equality goes to the positive class."""
    auc=compute_roc_auc(positive,negative)
    t=number(cutoff)
    return dict(auc=auc,cutoff=t,true_positive=int((np.asarray(positive)>=t).sum()),
              false_positive=int((np.asarray(negative)>=t).sum()),positive=len(positive),negative=len(negative))


def volume_panel(panel,levels):
    """Repeat pinned audio inputs at declared dB settings. Keep related variants together."""
    spec=panel_spec(panel)
    gains=list(map(number,levels))
    require(gains and len(gains)==len(set(gains)) and min(gains)>=-120 and max(gains)<=60,"Choose distinct valid gains")
    samples=[]
    for row in spec["cases"]:
        data=row["input"]
        require(type(data)is dict and {"sha256","asset"}<=set(data) and "gain_db"not in data.get("view",{}),
                "Use pinned clips at their original gain")
        for i,gain in enumerate(gains):
            view=dict(data.get("view",{}))
            if gain:view["gain_db"]=gain
            samples.append(dict(row,id=f"{row['id']}/{i}",group=f"{row.get('group','original')} {gain:g} dB",
                              input=dict(data,view=view)))
    return panel_spec(dict(spec,cases=samples))


def eval_core_wer(project,revision,panel,runner,**settings):
    """Run complete speech grading with per-source and per-condition accounting."""
    spec=panel_spec(panel)
    require(all(c.get("grade")in ("wer","cer")for c in spec["cases"]),"Use WER or CER reference checks")
    return evaluate(project,revision,spec,runner,**settings)
