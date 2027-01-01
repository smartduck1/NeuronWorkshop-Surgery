"""These tests run without any model, corpus or training dependency."""
import itertools,math,unittest,json,tempfile
from pathlib import Path
import numpy as np
from wsp_interactions import exact,compare,from_runs,paired
from vision_inputs import digest,write
from wsp_gapcodec import apply,vector
class CoalitionTest(unittest.TestCase):
    def test_reference_order_average(self):
        rng=np.random.default_rng(284)
        for n in [1,2,3,4,5]:
            x=rng.uniform(0,8,(2**n,7))
            result,p=exact(x)
            expected=np.zeros((n,7))
            for order in itertools.permutations(range(n)):
                m=0
                for i in order:
                    expected[i]+=(x[m]-x[m|1<<i])/math.factorial(n);m|=1<<i
            np.testing.assert_allclose(result,expected,atol=1e-10)
            np.testing.assert_allclose(p,p.transpose(1,0,2))
    def test_synergy_harm_and_null(self):
        x=[[5,1],[5,2],[5,1],[0,1]]*2
        v,p=exact(x)
        np.testing.assert_array_equal(v[2],[0,0])
        np.testing.assert_array_equal(p[1,0],[5,1])
        self.assertEqual(v[0,0],2.5)
        self.assertLess(v[0,1],0)
        stats=compare(x,['s','q','u'],['f','g'],['g1','g2'])
        self.assertEqual(stats['cases'][1]['risk'],'s')
        self.assertEqual(stats['cases'][1]['support'],'q')
    def test_disallow_silent_pair_break(self):
        for x in [[[1],[2],[3]],[[1],[np.nan]],[[np.inf],[5]]]:
            with self.assertRaises(ValueError):exact(x)
        with self.assertRaises(ValueError):compare([[1,1],[2,1]],['e'],['a','a'],['g','g'])
    def test_sampling_units(self):
        r=paired([3]*10+[-5],['one']*10+['two'],.5,500)
        self.assertEqual(r['balanced'],-1.)
        self.assertGreater(r['mean'],0)
        self.assertEqual(r['scene_losses'],1)
        self.assertIsNone(paired([2],['x'],0)['interval'])
    def test_changed_run(self):
        with tempfile.TemporaryDirectory()as t:
            root=Path(t);r=dict(edits=['q'],base='base',trials=[])
            for i in range(2):
                path=root/str(i)
                write(path,dict(edits=['q'],base='base',mask=i,cases=[dict(key='k0',group='scene',loss=i)]))
                r['trials'].append(dict(mask=i,file=path.name,sha256=digest(path)))
            write(root/'input',r)
            self.assertEqual(from_runs(root/'input')['result']['overall']['harmed'],1)
            with(root/'1').open('ab')as f:f.write(b' ')
            with self.assertRaisesRegex(ValueError,'changed trial'):from_runs(root/'input')

class CodecTest(unittest.TestCase):
    def test_keep_every_symbol(self):
        text='  전화  (02) 630-1954.  오른쪽문으로들어오세요　A15 준비가완료되었습니다!'
        codes,gaps=vector(text)
        z=np.full(len(codes),-3.)
        for word in ['들어오세요','완료되었습니다']:
            i=text.index(word);z[sum(not c.isspace()for c in text[:i])]=3.
        self.assertEqual(apply(text,z),'  전화  (02) 630-1954.  오른쪽문으로 들어오세요　A15 준비가 완료되었습니다!')
        self.assertEqual(apply(text,-np.ones_like(z)),text)
    def test_eligible(self):
        self.assertEqual(vector('다시 오세요.')[1],[-1,0,1,0,0,-1])
        self.assertEqual(apply('대구 12-24',np.ones(9)),'대구 12-24')
if __name__=='__main__':unittest.main()
