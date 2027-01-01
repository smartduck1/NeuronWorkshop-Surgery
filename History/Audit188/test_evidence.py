import copy,math,json,unittest
from wsp_evidence import assess,observation,rule_answer,sign_test,binom_upper,fingerprint,canonical,classify
def pack(cases,replies,**kw):
    contract=dict(cases=cases,split='hold',max_harm=.04,replays=2,**kw)
    def arm(key,i):
        data=[]
        for case,(a,b) in zip(cases,replies,strict=True):
            runs=[rule_answer(case,b if i else a,str(j))for j in range(2)]
            data.append({'id':case['id'],'runs':runs})
        return {'contract':fingerprint(contract),'checkpoint':key,'environment':'local','rows':data}
    return contract,dict(parent=arm('a',0),candidate=arm('b',1))
def item(i,**over):
    return dict(dict(id=str(i),input='image'+str(i),group='photo'+str(i),slice='public',criterion='meaning',
        accept=['Side Street Entrance','Entrance via the side street'],reject=['Exit to the station']),**over)
A='Side Street Entrance'
B='Entrance via the side street'
C='Exit to the station'
class Evidence(unittest.TestCase):
    def test_no_regression_from_paraphrase_or_case(self):
        r=assess(*pack([item(0),item(1)],[(A,B),(B,' entrance via the Side  street ')]))
        self.assertEqual(r['counts'],{'equivalent':2})
        self.assertEqual([r[k]for k in ('wins','losses','drift')],[0,0,2])
        self.assertFalse(r['eligible'])
    def test_open_rubric_abstains(self):
        r=assess(*pack([item(1)],[(A,'Enter via side street')]))
        self.assertEqual((r['losses'],r['unresolved_groups'],r['possible_additional_harm']),(0,1,1))
    def test_predeclared_noncase(self):
        c=item(1,applies=False,exclude_reason='row contains no letters')
        r=assess(*pack([c],[(A,C)]))
        self.assertEqual((r['groups'],r['counts']),(0,{'out_of_scope':1}))
        with self.assertRaises(ValueError):assess(*pack([item(0,applies=False)],[(A,C)]))
    def test_weak_recovery_doesnt_pad_safety(self):
        x=assess(*pack([item(i)for i in range(67)],[(C,A)]*64+[(C,C)]*2+[(B,B)]))
        self.assertEqual(x['at_risk'],1)
        self.assertAlmostEqual(x['harm_upper'],.95)
        self.assertFalse(x['eligible'])
    def test_mixed_page_counts_as_harm(self):
        x=assess(*pack([item(i,group='a')for i in range(11)],[(C,A)]*10+[(A,C)]))
        self.assertEqual((x['groups'],x['losses'],x['wins'],x['mixed_in_losses']),(1,1,0,1))
    def test_aa_conflicting_judge_and_duplicate(self):
        c,d=pack([item(1)],[(A,A)])
        d['parent']['checkpoint']='b'
        x=assess(c,d)
        self.assertIn('control_comparison',x['reasons'])
        a,b=d['candidate']['rows'][0]['runs']
        a['state']=b['state']='fail'
        r=assess(c,d)
        self.assertEqual(r['unresolved_groups'],1)
        self.assertIn('judge_conflict',r['records'][0]['flags'])
        self.assertEqual(r['losses'],0)
        a['run']=b['run']
        with self.assertRaises(ValueError):assess(c,d)
    def test_two_correct_variants_across_repeats(self):
        runs=[observation(x,'pass','exact',str(i))for i,x in enumerate((A,B))]
        r=classify(runs,list(reversed(runs)),2)
        self.assertEqual(r['status'],'preserved')
        self.assertEqual(r['parent_variants'],2)
    def test_instability_is_review_not_fix(self):
        c,d=pack([item(0)],[(C,A)])
        d['parent']['rows'][0]['runs'][1]=rule_answer(c['cases'][0],A,'1')
        r=assess(c,d)
        self.assertEqual(r['wins'],0)
        self.assertIn('parent_unstable',r['records'][0]['flags'])
    def test_missing_replay_and_timeouts(self):
        c,d=pack([item(0),item(1)],[(C,A),(A,A)])
        d['candidate']['rows'].pop(0)
        d['candidate']['rows'][0]['runs'][1]['state']='error'
        r=assess(c,d)
        self.assertEqual(r['unresolved_groups'],2)
        self.assertIn('insufficient_replays',r['records'][0]['flags'])
        self.assertIn('run_error',r['records'][1]['flags'])
    def test_bad_contract(self):
        c,d=pack([item(0)],[(A,C)])
        d['candidate']['environment']='other'
        with self.assertRaises(ValueError):assess(c,d)
        d['candidate']['environment']='local'
        c['cases'][0]['accept'].append(C)
        with self.assertRaises(ValueError):assess(c,d)
        with self.assertRaises(ValueError):rule_answer(c['cases'][0],C)
        with self.assertRaises(ValueError):assess(*pack([item(0),item(0)],[(A,B),(B,C)]))
        with self.assertRaises(ValueError):assess(*pack([item(0),item(1,input='image0')],[(A,B),(B,C)]))
    def test_exact_key_and_normalization(self):
        self.assertEqual(rule_answer(item(1,exact=True,exhaustive=True),B.lower())['state'],'fail')
        self.assertEqual(rule_answer(item(1,accept=['café']),'cafe\u0301')['state'],'pass')
        self.assertEqual(rule_answer(item(1,accept=['1/4']),'4')['state'],'review')
    def test_signal_and_multiple_comparisons(self):
        rows=[item(i)for i in range(400)]
        replies=[(C,A)]*8+[(A,B)]*392
        r=assess(*pack(rows,replies))
        self.assertTrue(r['eligible'])
        weaker=assess(*pack(rows,replies,comparisons=40))
        self.assertFalse(weaker['eligible'])
        self.assertIn('weak_gain_evidence',weaker['reasons'])
        self.assertGreater(weaker['harm_upper'],r['harm_upper'])
        contract,d=pack(rows,replies)
        contract['split']='diagnostic'
        for v in d.values():v['contract']=fingerprint(contract)
        self.assertIn('exploratory_split',assess(contract,d)['reasons'])
    def test_sign(self):
        for n in range(40):
            for w in range(n+1):
                self.assertAlmostEqual(sign_test(w,n-w),sum(math.comb(n,k)for k in range(w,n+1))/2**n)
        self.assertIsNone(binom_upper(0,0))
        self.assertAlmostEqual(binom_upper(0,100),.02951304960703993)
        self.assertAlmostEqual(binom_upper(1,2),math.sqrt(.95))
        for n in (4,40,350,800):
            for h in (1,n//2,n-1):
                p=binom_upper(h,n)
                self.assertAlmostEqual(sum(math.comb(n,k)*p**k*(1-p)**(n-k)for k in range(h+1)),.05,places=9)
if __name__=='__main__':unittest.main()
