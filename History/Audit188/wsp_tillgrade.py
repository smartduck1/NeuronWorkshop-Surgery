"""Separate reading order, recognition, protected fields and visible translations.

Use a whole-panel manifest. Count both omissions and extra material, including
repeated numbers. Reading order uses only unique matched anchors. The lexicon
indicators are positive evidence, not an automatic meaning verdict. Keep a
different wording available for bilingual inspection.
"""
from pathlib import Path
import argparse,re,unicodedata,json
from collections import Counter
from rapidfuzz.distance import Levenshtein,LCSseq
from vision_inputs import check,digest,read,write,sha

def norm(s):
    return ''.join(ch for ch in unicodedata.normalize('NFKD',s.casefold())if not unicodedata.combining(ch))

def words(s):return re.findall(r"[^\W_]+",norm(s))
def numbers(s):return re.findall(r'\d+(?:[.,]\d+)*',norm(s))
def stream(s):return ''.join(words(s))
def bag(a,b):
    ca,cb=Counter(a),Counter(b)
    return dict(n=len(a),matched=sum((ca&cb).values()),missing=sum((ca-cb).values()),
        extra=sum((cb-ca).values()),lcs=LCSseq.similarity(a,b))
def order(expected,actual):
    # No deletion or reassignment of equal-priced rows. Ambiguous keys
    # do not determine reading order. They remain in the field metrics.
    a,b=Counter(expected),Counter(actual)
    where={s:i for i,s in enumerate(actual)if a[s]==b[s]==1}
    indices=[where[s]for s in expected if s in where]
    inversions=sum(i>j for k,i in enumerate(indices)for j in indices[k+1:])
    return dict(anchors=len(indices),possible=len(indices)*(len(indices)-1)//2,swaps=inversions,pages_swapped=int(inversions>0))

VOCAB={
'en':dict(quantity='qty|quantity|count|no|quantities',amount='amount|value|total|line total',price='price|cost',
        code='code|id|sku',item='item|article|product',product='product|item|article',description='description|designation|item name',
        units='units|pieces|pcs|qty|quantity',unit='unit price|unit cost|price per unit|price each'),
'es':dict(quantity='cant|cantidad|uds|unidades',amount='importe|total|monto|valor',price='precio|costo|coste',
        code='código|cód|id',item='artículo|producto|elemento|ítem',product='producto|artículo',description='descripción|denominación',
        units='uds|unidades|und|cantidad',unit='precio unitario|precio por unidad|costo unitario')}
def found(key,tgt,src):
    if tgt not in VOCAB:return False
    val=' '+' '.join(words(src))+' '
    return any(' '+' '.join(words(s))+' 'in val for s in VOCAB[tgt][key].split('|'))

def sources(bank):
    if (bank/'answers.json').is_file():
        labels=read(bank/'answers.json')
        check(digest(bank/'credits.json')==labels['images'],'changed grid')
        return labels['pages'],digest(bank/'answers.json')
    labels=read(bank/'plan.json')
    check(digest(bank/'private.json')==labels['cases'],'changed source rows')
    truth={}
    for page in read(bank/'private.json'):
        text=page['lines']
        # This provider's schema contains exactly four commercial headings.
        expect=['code','description','quantity','amount']
        anchor=next((i for i,s in enumerate(text)if all(t in words(s) for t in ('codigo','descripcion','cant','importe'))),None)
        check(anchor is not None,'unrecognised schema. Provide labeled headings.')
        truth[page['key']+'.png']=dict(lang='es',tgt='en',control=False,form=page['px'],lines=[
            dict(text=s,role='field')for s in text],sha256=page['file'],titles=expect,header=text[anchor])
    check(len(truth)==labels['n'],'missing cases')
    return truth,digest(bank/'plan.json')

def score(p,t):
    base='\n'.join(l['text']for l in t['lines'])
    heads=[r for r in t['lines']if r['role'].startswith('heading/')]
    titles=t.get('titles',[r['role'].split('/')[1]for r in heads])
    header=words(t.get('header',' '.join(r['text']for r in heads)))
    # Limit the semantic probe to OCR blocks supported by the source heading.
    # This prevents a total in the footer getting credit for an amount heading.
    candidates=[]
    for block in p['blocks']:
        w=words(block['source'])
        if w and not(Counter(w)-Counter(header)):candidates.append(block)
    orig=p['original']or'';out=p['translated']or''
    expected,actual=words(base),words(orig)
    n0,n1,n2=map(numbers,(base,orig,out))
    review=Counter(header)-Counter(w for b in candidates for w in words(b['source']))
    values=dict(n=1,source_ok=int(p['src']==t['lang']),target_ok=int(p.get('tgt')==t['tgt']),
        calls=p['calls'],visible=sum(bool(b.get('shown'))for b in p['blocks']),
        off_canvas=sum(bool(b.get('translation'))and not b.get('shown')for b in p['blocks']),
        empty=int(not out),chars=len(stream(base)),edits=Levenshtein.distance(stream(base),stream(orig)),
        headings=len(titles),header_complete=int(bool(titles) and not review),title_words_lost=sum(review.values()),
        blocks=len(p['blocks']),called_header=sum(b.get('glossary')is True for b in candidates),
        control=int(t['control']),register_on_control=int(t['control'] and any(b.get('register')for b in p['blocks'])))
    for col in ['translation','shown']:
        text=' '.join(b.get(col)or''for b in candidates)
        found_count=sum(found(k,t['tgt'],text)for k in titles)
        values[col+'_hits']=found_count
        values[col+'_full']=int(bool(titles) and found_count==len(titles))
    for key,data in [('word',bag(expected,actual)),('ocr',bag(n0,n1)),('transfer',bag(n1,n2)),
                      ('delivered',bag(n0,n2)),('order',order(expected,actual))]:
        for k,v in data.items():values[key+'_'+k]=v
    return values

def report(folder,truth,subset):
    meta=read(folder/'plan.json')
    q=folder/'private.ndjson'
    entries=list(map(json.loads,q.read_bytes().splitlines()))
    rows=[r for r in entries if 'page'in r]
    check(rows and len(rows)==len({r['file']for r in rows})==entries[-1]['complete'],'incomplete')
    if not subset:check(set(truth)=={r['file']for r in rows},'incomplete panel')
    scores={};groups={};summary=Counter()
    for r in rows:
        name=r['file']
        t=truth[name]
        check(digest(folder/'bank'/name)==t['sha256'],'unpaired image')
        v=score(r,t)
        scores[name]=v;summary.update(v)
        for k in ('lang','form','control'):
            groups.setdefault(k+'/'+str(t[k]),Counter()).update(v)
    print(folder.name,{k:summary[k]for k in ['n','source_ok','target_ok','word_missing','word_extra','order_swaps','order_pages_swapped','ocr_missing','ocr_extra','transfer_missing','transfer_extra','visible','headings','translation_hits','shown_hits','off_canvas']})
    return dict(plan=digest(folder/'plan.json'),rows=digest(q),model=meta['model'],context=meta['prompts']['context'],
        summary=summary,groups=groups,scores=scores)

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('bank',type=Path);a.add_argument('out',type=Path);a.add_argument('runs',type=Path,nargs='+')
    a.add_argument('--subset',action='store_true')
    p=a.parse_args()
    t,key=sources(p.bank)
    runs={r.name:report(r,t,p.subset)for r in p.runs}
    check(len(runs)==len(p.runs)and len({tuple(sorted(r['scores']))for r in runs.values()})==1,'case mismatch')
    check(len(set(r['model']for r in runs.values()))==1,'different translation weights')
    write(p.out,dict(program=digest(__file__),manifest=key,subset=p.subset,runs=runs))
