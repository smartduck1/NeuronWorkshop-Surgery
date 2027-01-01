"""Audit additions and losses at the same location, with one-to-one assignment.
The public CORD transcription covers selected fields. Unconfirmed additions
are not automatically wrong. Count them and require direct review.
"""
from pathlib import Path
from collections import Counter
import argparse,json
from vision_inputs import read,digest,check,write
from wsp_fieldmap import assignment,tokens

def changes(a,b,truth):
    old=assignment(truth,a)
    new=assignment(truth,b)
    stable=assignment(a,b)
    extra=set(range(len(b)))-set(stable.values())
    gone=set(range(len(a)))-stable.keys()
    now=set(new.values())
    then=set(old.values())
    numeric=lambda item:any(c.isdigit()for c in item[0])
    return dict(pages=1,reference=len(truth),before=len(old),after=len(new),
        gained=len(new.keys()-old.keys()),lost=len(old.keys()-new.keys()),
        removed_observations=len(gone),removed_backed=len(gone&then),
        added=len(extra),added_backed=len(extra&now),added_unconfirmed=len(extra-now),
        added_numbers=sum(numeric(b[i])for i in extra),
        numbers_unconfirmed=sum(numeric(b[i])for i in extra-now))

def batch(bank,left,right):
    def load(key):
        meta=read(key/'cord_plan.json')
        check(meta['benchmark']==digest(bank/'plan.json') and
            read(bank/'plan.json')['cases']==digest(bank/'private.json'),'references changed')
        refs={'cord_'+i['key']+'.png':i for i in read(bank/'private.json')[meta["lo"]:meta["hi"]]}
        rows=[json.loads(t) for t in (key/'private.ndjson').read_bytes().splitlines()]
        check('complete' in rows[-1],'incomplete trial')
        result={r["file"]:r["new"]for r in rows if r.get("file")in refs}
        check(result.keys()==refs.keys() and len(result)==sum(r.get("file")in refs for r in rows),"case mismatch")
        return refs,result,dict(plan=digest(key/'plan.json'),predictions=digest(key/'private.ndjson'))
    refs,old,left_hash=load(left)
    baseline,new,right_hash=load(right)
    check(refs==baseline,"different cohorts")
    total=Counter()
    unknown=[]
    def observations(row):
        check(not row['lines'] or 'geometry'in row,'recognized text missing geometry')
        return [x for (_,text,_),q in zip(row['lines'],row.get('geometry',[]),strict=True) for x in tokens(text,q)]
    for name,item in refs.items():
        truth=[t for w in item["words"]for t in tokens(w["text"],w["box"])]
        delta=changes(observations(old[name]),observations(new[name]),truth)
        total.update(delta)
        if delta['added_unconfirmed'] or delta['lost']:unknown.append(name)
    return dict(left=left_hash,right=right_hash,corpus=digest(bank/'plan.json'),summary=dict(total),review=unknown)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['bank','left','right','output']:p.add_argument(key,type=Path)
    a=p.parse_args()
    check(not a.output.exists(),'report exists')
    result=batch(a.bank,a.left,a.right)
    print(result['summary'])
    write(a.output,result)
