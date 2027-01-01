"""Score recognized words against locations, with one-to-one matching.

CORD only labels selected fields. Report recall of those values. Unmatched
predictions outside the annotations cannot be classified as false positives.
Scores are case-insensitive. Number punctuation, signs and leading zeros are
preserved. The x position of an OCR token is estimated from character offsets
within its detected line. A token may never satisfy two reference locations.
"""
from pathlib import Path
import argparse,json,re,math,unicodedata
from collections import Counter,defaultdict
from vision_inputs import read,write,check,digest

PATTERN=re.compile(r'[+\-−]?\d+(?:[.,:/-]\d+)*(?:[%％])?(?![^\W_])|[^\W_]+(?:[\-_/][^\W_]+)*(?:[%％])?')
def units(text):
    value=unicodedata.normalize("NFKC",text).casefold().strip()
    for q in PATTERN.finditer(value):
        yield q.group(0),.5*(q.start()+q.end())/len(value),(q.end()-q.start())/len(value)

def coordinates(box):
    check(len(box)==4 and all(len(p)==2 and all(math.isfinite(z)for z in p)for p in box),'invalid quadrilateral')
    a,b,c,d=box
    dx=(b[0]+c[0]-a[0]-d[0])*.5;dy=(b[1]+c[1]-a[1]-d[1])*.5
    w=max(1.,math.hypot(dx,dy))
    h=max(1.,(math.dist(a,d)+math.dist(b,c))*.5)
    return sum(x for x,y in box)*.25,sum(y for x,y in box)*.25,w,h,dx/w,dy/w

def tokens(text,box):
    x,y,w,h,c,s=coordinates(box)
    for token,t,size in units(text):
        yield token,(x+(t-.5)*w*c,y+(t-.5)*w*s,w*size,h,c,s,w)

def near(a,b):
    """Use perpendicular distance to the predicted text line to identify the row."""
    x,y,w,h,_,_,_=a
    u,v,r,s,c,d,width=b
    along=abs((u-x)*c+(v-y)*d)
    across=abs((v-y)*c-(u-x)*d)
    tol=max(2.,.52*min(max(h,s),1.9*h))
    sideways=max(3.,1.15*max(h,s),.14*width,.68*max(w,r))
    if across>tol or along>sideways:return None
    return across/tol+along/sideways

def assignment(gold,predictions):
    right=defaultdict(list)
    for i,(label,point)in enumerate(predictions):right[label].append((i,point))
    choices={}
    for i,(label,a)in enumerate(gold):
        choices[i]=sorted((d,j) for j,b in right[label] if (d:=near(a,b))is not None)
    # Short augmenting paths preserve maximum cardinality even when two prices
    # on a page have the same text. Never allocate two copies of one numeral.
    owner={}
    def claim(i,seen):
        for _,j in choices[i]:
            if j in seen:continue
            seen.add(j)
            if j not in owner or claim(owner[j],seen):
                owner[j]=i
                return True
        return False
    for i in sorted(choices,key=lambda i:(len(choices[i]),choices[i],i)):claim(i,set())
    return {i:j for j,i in owner.items()}

def match(gold,predictions):
    return set(assignment(gold,predictions))

def page(ref,row):
    gold=[];groups=defaultdict(set);kinds={}
    for w in ref['words']:
        for token in tokens(w['text'],w['box']):
            key=(w['group'],w['role'])
            groups[key].add(len(gold))
            kinds[key]=w['category']
            gold.append(token)
    def sets(side):
        b=row[side]
        pred=[token for (_,txt,_),box in zip(b['lines'],b.get('geometry',[]),strict=True)for token in tokens(txt,box)]
        a=match(gold,pred)
        return a,{g for g,ix in groups.items()if ix<=a}
    before,gb=sets('legacy')
    after,ga=sets('new')
    def result(scope,x,y):
        return dict(n=len(scope),before=len(x&scope),after=len(y&scope),gained=len((y-x)&scope),lost=len((x-y)&scope))
    word_ids=set(range(len(gold)))
    prices={k for k,c in kinds.items()if k[1]=='value' and 'price'in c}
    summary=dict(tokens=result(word_ids,before,after),
        digit_tokens=result({i for i,(t,_) in enumerate(gold)if any(c.isdigit()for c in t)},before,after),
        fields=result({k for k in groups if k[1]=='value'},gb,ga),
        prices=result(prices,gb,ga),totals=result({k for k in prices if kinds[k]=='total.total_price'},gb,ga),
        items=result({k for k in groups if k[1]=='value' and kinds[k]=='menu.nm'},gb,ga))
    return dict(page=row['file'],scores=summary,old_ms=row['legacy']['ms'],new_ms=row['new']['ms'],picked=row['new']['picked'],
        extra=row['new'].get('retried',0),accepted=row['new'].get('accepted',0),detail=row['new'].get('detail',False),
        recovered=row['new'].get('added',0),fixed=sorted(after-before),lost=sorted(before-after))

def evaluate(refs,rows):
    pages={k:v for k,v in refs.items() if v.get('kind')=='cord'}
    logs=[]
    for r in rows:
        if 'file'not in r or not r['file'].startswith('cord_'):continue
        check(r['file']in pages,'unexpected or duplicate CORD page')
        logs.append(page(pages.pop(r['file']),r))
    check(logs and not pages,'missing CORD pages')
    summary={}
    for field in logs[0]['scores']:
        stats=[r['scores'][field]for r in logs]
        totals={k:sum(v[k]for v in stats)for k in stats[0]}
        summary[field]=dict(**totals,better_pages=sum(v['after']>v['before']for v in stats),
                          worse_pages=sum(v['after']<v['before']for v in stats))
    return dict(pages=len(logs),summary=summary,cases=logs,metric='spatial exact-token recall, casefolded, valid_line only',
        legacy_ms=sum(x['old_ms'] for x in logs),new_ms=sum(x['new_ms'] for x in logs))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('bank','run','out'):p.add_argument(k,type=Path)
    a=p.parse_args()
    plan=read(a.run/'cord_plan.json')
    check(digest(a.bank/'plan.json')==plan['benchmark']and digest(a.bank/'private.json')==read(a.bank/'plan.json')['cases'],'reference drift')
    ref={'cord_'+r['key']+'.png':r for r in read(a.bank/'private.json')[plan['lo']:plan['hi']]}
    rows=[json.loads(x)for x in (a.run/'private.ndjson').read_bytes().splitlines()]
    report=evaluate(ref,rows)
    write(a.out,report)
    print(report['summary'])
