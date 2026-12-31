"""Reproduce sparse bounds, exhaustive small checks and a timed comparison without a model.

Run with python -m examples.partial_credit from the source folder.
"""
from __future__ import annotations
from itertools import product,permutations
from fractions import Fraction
from statistics import median
import time,json,math
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from workshop_core.credit import binary_bounds,priority
from workshop_lab.evidence.bounds import bounds
from workshop_lab.evidence.cube import word


def oracle(full,n):
    """Enumerate activation orders independently of the interval code."""
    total=[0]*n
    for order in permutations(range(n)):
        mask=0
        for i in order:
            after=mask|1<<i
            total[i]+=full[after]-full[mask]
            mask=after
    return [Fraction(t,math.factorial(n))for t in total]


def verify():
    labels=["x","y","z"]
    table=[]
    for vals in product((0,1),repeat=8):
        a,b,c=oracle(vals,3)
        table.append((vals,[a,b,c,a-b,b-c]))
    count=0
    for rows in product((0,1,None),repeat=8):
        seen={word(i,3):v for i,v in enumerate(rows)if v is not None}
        choices=[y for vals,y in table if all(v is None or vals[i]==v for i,v in enumerate(rows))]
        result=binary_bounds(labels,seen,contrasts=[["x","y"],["y","z"]])
        for i,interval in enumerate(result["groups"]+result["contrasts"]):
            den=int(interval["units"])
            if (min(y[i]for y in choices)!=Fraction(int(interval["low_units"]),den)or
                max(y[i]for y in choices)!=Fraction(int(interval["high_units"]),den)):
                raise ValueError("Exhaustive calculation disagrees")
            count+=1
    return count


def direct(rows):
    """Independent four-switch baseline. Precompute coefficients then enumerate all missing grades."""
    width=len(rows).bit_length()-1
    weights=[]
    for i in range(width):
        col=[]
        for mask in range(len(rows)):
            included=bool(mask&1<<i)
            k=mask.bit_count()-int(included)
            col.append((1 if included else -1)/(width*math.comb(width-1,k)))
        weights.append(col)
    low=[math.inf]*width
    high=[-math.inf]*width
    for full in product(*[(0,1)if x is None else (x,)for x in rows]):
        for j,coef in enumerate(weights):
            value=math.fsum(c*y for c,y in zip(coef,full))
            low[j]=min(low[j],value)
            high[j]=max(high[j],value)
    return list(zip(low,high))


def bench():
    design=[None]*16
    for i,v in [(0,0),(1,1),(15,1)]:design[i]=v
    def exact(d):return list(bounds(d)["credits"].values())
    if not all(math.isclose(x,y,abs_tol=1.e-12)
            for a,b in zip(direct(design),exact(design),strict=True)for x,y in zip(a,b,strict=True)):
        raise ValueError("Intervals disagree")
    data={}
    for method,reps in [(direct,1),(exact,200)]:
        timings=[]
        for _ in range(7):
            start=time.perf_counter()
            for _ in range(reps):method(design)
            timings.append((time.perf_counter()-start)*1000/reps)
        data[method.__name__]=dict(median_ms=median(timings),samples=timings,repeats_per_sample=reps)
    data["ratio"]=data["direct"]["median_ms"]/data["exact"]["median_ms"]
    return data


def demo():
    n=4096
    labels=[str(i)for i in range(n)]
    grades={"0"*n:0,"1"*n:1,"01"*(n//2):1,"10"*(n//2):0}
    start=time.perf_counter()
    result=binary_bounds(labels,grades)
    return dict(switches=n,observations=len(grades),intervals=len(result["groups"]),
                seconds=time.perf_counter()-start,missing_digits=len(result["unmeasured"]))


if __name__=="__main__":
    print(json.dumps(dict(verified=verify(),four_switches=bench(),sparse=demo()),indent=2))
