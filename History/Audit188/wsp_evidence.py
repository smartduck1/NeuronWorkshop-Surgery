"""Compare evidence from two checkpoints without equating output drift with damage.

One contract is frozen before either side is graded. A repeated prompt, a page
of labels, or several clips from one speaker can share a single independent
group. Status is conditional on supplied judgements, the grouping and the
sampling assumptions. No model is written or promoted by this program.
"""
from __future__ import annotations
import argparse,hashlib,json,math,re,unicodedata
from collections import Counter,defaultdict
from pathlib import Path

def canonical(x):
    return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def fingerprint(x):return hashlib.sha256(canonical(x)).hexdigest()
def require(v,msg):
    if not v:raise ValueError(msg)
def text(x):return isinstance(x,str)and bool(x.strip())
def index(rows):
    require(isinstance(rows,list)and rows,'expected nonempty row list')
    result={}
    for row in rows:
        require(isinstance(row,dict)and text(row.get('id')),'missing ID')
        require(row['id'] not in result,'duplicate ID: '+row['id'])
        result[row['id']]=row
    return result

def observation(answer,state,why,run='1'):
    """Keep an answer fingerprint and reason, not the private answer itself."""
    record={'run':run,'state':state,'why':why,'fingerprint':fingerprint(answer)}
    validate(record)
    return record
def validate(r):
    require(isinstance(r,dict)and text(r.get('run')),'no run ID')
    require(isinstance(r.get('state'),str)and r['state']in {'pass','fail','review','error'},'bad outcome')
    require(text(r.get('why')),'missing evidence basis')
    require(text(r.get('fingerprint'))and re.fullmatch('[a-f0-9]{64}',r['fingerprint']),'bad fingerprint')

def rule_answer(contract,answer,run='1'):
    """For an open set of translations, missing an alias is inconclusive."""
    require(isinstance(answer,str),'expected a text answer')
    accepts=contract.get('accept')
    rejects=contract.get('reject',[])
    exact=contract.get('exact',False);closed=contract.get('exhaustive',False)
    require(isinstance(accepts,list)and accepts and isinstance(rejects,list)and all(text(v)for v in accepts+rejects),'invalid aliases')
    require(type(exact)==bool and type(closed)==bool,'invalid alias policy')
    def norm(s):
        return s if exact else ' '.join(unicodedata.normalize('NFC',s).casefold().split())
    yes=set(map(norm,accepts));no=set(map(norm,rejects))
    require(yes.isdisjoint(no),'ambiguous answer key')
    y=norm(answer)
    if y in yes:return observation(answer,'pass','accepted answer',run)
    if y in no:return observation(answer,'fail','known incorrect answer',run)
    if closed:return observation(answer,'fail','outside exhaustive answer key',run)
    return observation(answer,'review','unlisted answer with open rubric',run)

def binom_upper(h,n,alpha=.05):
    """One-sided Clopper-Pearson bound assuming independent sampled groups."""
    require(type(h)==int and type(n)==int and 0<=h<=n and 0<alpha<1,'bad binomial input')
    if n==0:return None
    if n==h:return 1.
    if h==0:return -math.expm1(math.log(alpha)/n)
    def cdf(p):
        # Sum relative to the largest term for numerical stability.
        lp=math.log(p);lq=math.log1p(-p)
        v=[c+k*lp+(n-k)*lq for k,c in enumerate(coeff)]
        m=max(v)
        return math.exp(m)*math.fsum(math.exp(x-m)for x in v)if m>-745 else 0.
    coeff=[math.lgamma(n+1)-math.lgamma(n-k+1)-math.lgamma(k+1)for k in range(h+1)]
    lo=h/n;hi=1.
    for _ in range(58):
        mid=(lo+hi)/2
        if mid in (lo,hi):break
        if cdf(mid)>alpha:lo=mid
        else:hi=mid
    return hi

def sign_test(w,l):
    """Exact one-sided sign test. Ties are removed before testing."""
    require(type(w)==int and type(l)==int and min(w,l)>=0,'invalid discordant counts')
    n=w+l
    if not n or not w:return 1.
    if not l:return math.ldexp(1.,-w)
    k=min(w-1,l)
    term=1;total=1
    for j in range(1,k+1):
        term=term*(n-j+1)//j
        total+=term
    tail=total/(1<<n)
    return tail if l<=w-1 else 1.-tail

def classify(a,b,minimum):
    """A/B disagreement and A/A instability are different phenomena."""
    answers={}
    states=[];values=[];flags=[]
    for arm,data in (('parent',a),('candidate',b)):
        require(isinstance(data,list),'expected runs')
        identifiers=set();outcomes=set();seen=set()
        for r in data:
            validate(r)
            require(r['run']not in identifiers,'duplicate repeat label')
            identifiers.add(r['run'])
            y=r['fingerprint'];v=r['state']
            if v in ('pass','fail'):
                if answers.setdefault(y,v)!=v:flags.append('judge_conflict')
            seen.add(y);outcomes.add(v)
        if len(identifiers)<minimum:flags.append('insufficient_replays')
        if 'error'in outcomes:flags.append('run_error')
        if 'review'in outcomes:flags.append('needs_review')
        if len(outcomes-{'error'})>1:flags.append(arm+'_unstable')
        states.append(next(iter(outcomes))if len(outcomes)==1 else None)
        values.append(seen)
    changed=values[0]!=values[1]
    if flags:status='unresolved'
    elif states==['pass','fail']:status='regression'
    elif states==['fail','pass']:status='repair'
    elif states==['pass','pass']:status='equivalent'if changed else 'preserved'
    else:status='wrong_changed'if changed else 'wrong_unchanged'
    return dict(status=status,changed=changed,flags=sorted(set(flags)),parent=states[0],candidate=states[1],
                parent_variants=len(values[0]),candidate_variants=len(values[1]))
def summarize(rows,alpha):
    groups=defaultdict(list)
    for row in rows:
        if row['status']!='out_of_scope':groups[row['group']].append(row)
    won=lost=mixed=unknown=quiet=at_risk=risk_unknown=stable_wrong=0
    for cases in groups.values():
        outcomes={r['status']for r in cases}
        bad='regression'in outcomes
        good='repair'in outcomes
        unsure='unresolved'in outcomes
        # Do not pad the denominator with cases where the parent was already wrong.
        at_risk+=any(r['parent']=='pass' or r['status']=='unresolved'for r in cases)
        if bad:
            lost+=1
            mixed+=good
        elif unsure:risk_unknown+=1
        elif good:won+=1
        elif outcomes<= {'wrong_changed','wrong_unchanged'}:stable_wrong+=1
        else:quiet+=1
        unknown+=unsure
    p=sign_test(won,lost)
    return dict(rows=len(rows),counts=dict(sorted(Counter(r['status']for r in rows).items())),
                drift=sum(r['changed']for r in rows),
                variable_parent=sum(r.get('parent_variants',0)>1 for r in rows),
                variable_candidate=sum(r.get('candidate_variants',0)>1 for r in rows),
                groups=len(groups),wins=won,losses=lost,mixed_in_losses=mixed,quiet=quiet,
                still_wrong=stable_wrong,unresolved_groups=unknown,at_risk=at_risk,
                possible_additional_harm=risk_unknown,raw_p=p,
                harm_upper=binom_upper(lost+risk_unknown,at_risk,alpha))

def assess(contract,arms):
    require(set(arms)=={'parent','candidate'},'expected exactly parent and candidate')
    cases=index(contract['cases'])
    tag=fingerprint(contract)
    kind=contract['split']
    require(kind in ('fit','select','diagnostic','hold','confirm'),'unknown split')
    alpha=contract.get('alpha',.05);family=contract.get('comparisons',1)
    ceiling=contract.get('max_harm',.01);minimum=contract.get('replays',2)
    require(type(family)is int and 0<family<=10**8 and type(minimum)is int and minimum>=1,'bad family size or repeat count')
    require(all(type(x)in (int,float)and math.isfinite(x)and 0<x<1 for x in (alpha,ceiling)),'invalid risk limit')
    index_by_arm={}
    partitions=set()
    for name,arm in arms.items():
        require(arm['contract']==tag,'rubric or case list changed')
        require(text(arm['checkpoint'])and text(arm['environment']),'missing provenance')
        partitions.add(arm['environment'])
        d=index(arm['rows'])
        require(not(d.keys()-cases.keys()),'undeclared cases')
        index_by_arm[name]=d
    require(len(partitions)==1,'different evaluation environment')
    out=[];lookup={}
    for key,case in cases.items():
        group=case.get('group')
        require(text(group)and text(case.get('slice'))and text(case.get('criterion')),'specify group, slice and criterion')
        identity=case.get('input')
        require(text(identity),'supply an input fingerprint or stable ID')
        require(lookup.setdefault(identity,group)==group,'same input counted as independent groups')
        require(type(case.get('applies',True))is bool,'invalid applicability')
        if not case.get('applies',True):
            require(text(case.get('exclude_reason')),'explain exclusion before seeing outputs')
            r=dict(status='out_of_scope',changed=False,flags=[],parent=None,candidate=None)
        else:
            runs=[index_by_arm[k].get(key,{}).get('runs',[])for k in ['parent','candidate']]
            r=classify(*runs,minimum)
        out.append(dict(id=key,group=group,slice=case['slice'],criterion=case['criterion'],**r))
    report=summarize(out,alpha/family)
    report['adjusted_p']=min(1.,family*report['raw_p'])
    reasons=[]
    if kind not in ('hold','confirm'):reasons.append('exploratory_split')
    if arms['parent']['checkpoint']==arms['candidate']['checkpoint']:reasons.append('control_comparison')
    if not report['groups']:reasons.append('no_applicable_cases')
    if minimum<2:reasons.append('single_run')
    if report['unresolved_groups']:reasons.append('inconclusive_cases')
    if report['losses']:reasons.append('confirmed_regressions')
    if report['adjusted_p']>alpha:reasons.append('weak_gain_evidence')
    if report['harm_upper']is None or report['harm_upper']>ceiling:reasons.append('harm_not_bounded')
    report.update(contract=tag,split=kind,alpha=alpha,comparisons=family,max_harm=ceiling,
                  parent=arms['parent']['checkpoint'],candidate=arms['candidate']['checkpoint'],
                  environment=arms['parent']['environment'],inputs={k:fingerprint(v)for k,v in arms.items()},
                  reasons=reasons,eligible=not reasons,
                  slices={s:summarize([r for r in out if r['slice']==s],alpha/family)for s in sorted({r['slice']for r in out})},
                  records=out)
    return report
def load(path):
    def unique(items):
        o={}
        for k,v in items:
            require(k not in o,'duplicate JSON key')
            o[k]=v
        return o
    return json.loads(path.read_bytes(),object_pairs_hook=unique)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('contract','parent','candidate','out'):p.add_argument(name,type=Path)
    a=p.parse_args()
    r=assess(load(a.contract),dict(parent=load(a.parent),candidate=load(a.candidate)))
    with a.out.open('xb')as f:f.write(canonical(r)+b'\n')
    print(json.dumps({k:r[k]for k in ('counts','groups','wins','losses','unresolved_groups','adjusted_p','harm_upper','eligible','reasons')}))
