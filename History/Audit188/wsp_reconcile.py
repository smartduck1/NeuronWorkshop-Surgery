"""Retain the original recognized lines and use a second view to recover uncovered text only.

The audit checks the multiset of individually correct fields before and after. A
higher total does not imply that an identifier remembered before was preserved.
"""
from __future__ import annotations
from pathlib import Path
import re,math,argparse
from collections import Counter
from rapidfuzz.distance import Levenshtein as L
from vision_inputs import read,write,digest,check

def geo(box):
    x=sum(q[0]for q in box)/4
    y=sum(q[1]for q in box)/4
    h=math.dist(box[0],box[3]);w=math.dist(box[0],box[1])
    angle=math.atan2(box[1][1]-box[0][1],box[1][0]-box[0][0])
    return x,y,w,h,angle

def order(lines):
    rows=[]
    for item in sorted(lines,key=lambda item:item[2][1]):
        _,_,(x,y,w,h,_),_=item
        if rows and abs(y-rows[-1][0])<.5*max(h,rows[-1][1]):rows[-1][2].append(item)
        else:rows.append([y,h,[item]])
    return [item for _,_,v in rows for item in sorted(v,key=lambda c:c[3])]

def overlaps(a,b):
    x,y,w,h,ang=a
    u,v,sw,sh,theta=b
    main=ang if w>=sw else theta
    c,s=math.cos(main),math.sin(main)
    dx=abs((u-x)*c+(v-y)*s);dy=abs((v-y)*c-(u-x)*s)
    return dy<=.54*max(h,sh) and dx<.5*(w+sw)-.18*min(w,sw)

def collect(row,conf):
    return [(t,v,geo(g),min(pt[0]for pt in g))for (t,v),g in zip(row['pred'],row['boxes'],strict=True)if t.strip() and v>=conf]

def fusion(base,new,conf=.86):
    recovered=[item for item in new if item[1]>=conf and not any(overlaps(prev[2],item[2])for prev in base)]
    return order(base+recovered) if recovered else base

def score(truth,pred):
    x=' '.join((' '.join(truth)).split())
    s=' '.join((' '.join(k[0]for k in pred)).split())
    sort=lambda a:' '.join(sorted(a.split()))
    a,b=sort(x),sort(s)
    return dict(edits=L.distance(a,b),stream=L.distance(x,s),chars=len(a),read=len(pred))

def retention(truth,prev,new,regex):
    c=lambda s:Counter(re.findall(regex,s))
    ref=c(' '.join(truth))
    old=c(' '.join(k[0]for k in prev))
    mod=c(' '.join(k[0]for k in new))
    gained=(mod&ref)-(old&ref);lost=(old&ref)-(mod&ref)
    return dict(fields=ref.total(),before=(old&ref).total(),after=(mod&ref).total(),
                gained=gained.total(),lost=lost.total(),extra_before=(old-ref).total(),extra_after=(mod-ref).total())

def compare(truth,base,new):
    return dict(**score(truth,new),numbers=retention(truth,base,new,r"\d+(?:[.,:/-]\d+)*"),
                  tokens=retention(truth,base,new,r"\S*\d\S*"))

def summary(rows,k):
    total=lambda keys:{v:sum(t[v]for t in keys)for v in keys[0]}
    a=[r['old']for r in rows];b=[r[k]for r in rows]
    return dict(n=len(rows),chars=sum(v['chars']for v in a),edits=sum(v['edits']for v in b),
        better=sum(y['edits']<x['edits']for x,y in zip(a,b)),worse=sum(y['edits']>x['edits']for x,y in zip(a,b)),
        stream=sum(y['stream']for y in b),stream_worse=sum(y['stream']>x['stream']for x,y in zip(a,b)),
        tokens=total([v['tokens']for v in b]),numbers=total([v['numbers']for v in b]))

def audit(source,focus,out):
    out.mkdir(exist_ok=False)
    check(read(source/'plan.json')['cases']==digest(source/'private.json')and read(focus/'plan.json')['test']==digest(source/'plan.json'),'bad ancestry')
    cases=read(source/'private.json')
    rows=[]
    for v in cases:
        rec=read(focus/(v['key']+'.json'))
        box=rec['result']['box']
        active=box and min(box[2]-box[0],box[3]-box[1])*5<=2560 and max(box[2]-box[0],box[3]-box[1])*3<=2560
        base=collect(rec['old'],.5)
        crop=collect(rec['new'],.5) if active else base
        versions={'old':base,'replace':crop}
        for conf in (.5,.75,.86,.92,.96):
            versions[f'add{round(conf*100)}']=fusion(base,crop,conf)if active else base
        stats={k:compare(v['lines'],base,x)for k,x in versions.items()}
        rows.append(dict(key=v['key'],px=v['px'],active=bool(active),**stats))
    report={label:summary(rows,label)for label in versions}
    for k,t in report.items():
        n=t['numbers'];u=t['tokens']
        print(k,t['edits'],t['better'],t['worse'],t['stream'],t['stream_worse'],n['gained'],n['lost'],n['extra_after'],u['gained'],u['lost'])
    write(out/'cases.json',rows)
    write(out/'summary.json',report)
    write(out/'lock.json',dict(source=digest(source/'plan.json'),parent=digest(focus/'plan.json'),cases=digest(out/'cases.json'),runtime=digest(__file__)))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('bank','parent','out'):p.add_argument(k,type=Path)
    v=p.parse_args()
    audit(v.bank,v.parent,v.out)
