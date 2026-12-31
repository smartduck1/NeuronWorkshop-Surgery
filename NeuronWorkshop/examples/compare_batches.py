"""Check that shared staging produces exactly the same immutable records as independent trials.

Run this from the source directory. Timings include writing, verifying and
committing every revision. The model is already open. All files are temporary.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import statistics
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from workshop_core import Project


def compare(mib=32,changes=8,repeats=3,*,independent_only=False):
    if min(mib,changes,repeats)<1:
        raise ValueError("Use a positive file size, trial count and repetitions")
    times={"separate":[],"together":[]}
    if independent_only:times.pop("together")
    with tempfile.TemporaryDirectory(prefix="workshop-compare-")as t:
        root=Path(t)
        path=root/"probe.npy"
        rng=np.random.default_rng(58446)
        x=rng.standard_normal((mib*256,1024),dtype=np.float32)
        np.save(path,x)
        del x
        expected=None
        for trial in range(repeats):
            for mode in list(times)[::(-1 if trial%2 else 1)]:
                j=Project(path,root/f"{mode}-{trial}")
                name=next(iter(j.model.slots))
                recipes=[dict(label=f"Scale {i+1}",edits=[dict(op="add",target=name,slice=[mib*128,107],value=(i+1)*.01)],
                             limits=dict(collateral=0,erased=0))for i in range(changes)]
                t0=time.perf_counter()
                ids=(j.stage_many(recipes)if mode=="together"else [j.stage(r)for r in recipes])
                times[mode].append(time.perf_counter()-t0)
                if expected is None:expected=ids
                if expected!=ids or len(set(ids))!=changes:raise RuntimeError("Per-trial revision identity changed")
                if len(j.ledger.list(deep=True))!=changes:raise RuntimeError("Missing payloads")
        medians={key:statistics.median(seq)for key,seq in times.items()}
        return dict(size_mib=mib,trials=changes,repeats=repeats,seconds=times,median_seconds=medians,
            ratio=medians["separate"]/medians["together"]if "together"in medians else None,ids=expected)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mib",type=int,default=32)
    p.add_argument("--changes",type=int,default=8)
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--independent-only",action="store_true")
    print(json.dumps(compare(**vars(p.parse_args())),indent=2))
