import math
import unittest
from wsp_fieldmap import tokens,near,match,page,evaluate,units
from wsp_reconcile import retention

def box(x,y,w=30,h=12,angle=0.):
    c=math.cos(angle);s=math.sin(angle)
    return [[x+i*c-j*s,y+j*c+i*s]for i,j in [(-w/2,-h/2),(w/2,-h/2),(w/2,h/2),(-w/2,h/2)]]

class FieldMap(unittest.TestCase):
    def test_wrong_row_or_column_is_not_credit(self):
        for angle in (-.12,0.,.1):
            a=list(tokens('12.50',box(10,50,angle=angle)))
            for pt in [(10,33),(10,67),(45,50)]:
                self.assertFalse(match(a,list(tokens('12.50',box(*pt,angle=angle)))))
            self.assertEqual(match(a,list(tokens('12.50',box(13,51,angle=angle)))),{0})
    def test_same_field_cannot_satisfy_both_rows(self):
        a=list(tokens('420',box(10,34)))
        b=list(tokens('420',box(10,38)))
        self.assertEqual(len(match(a+b,a)),1)
        self.assertEqual(len(match(a+b,a+b)),2)
    def test_ambiguous_occurrence_can_be_reassigned(self):
        data=lambda a:list(tokens('X',box(a,10,w=9,h=9)))
        self.assertEqual(len(match(data(7)+data(8),data(7)+data(17))),2)
    def test_numbered_tokens_are_exact(self):
        p=list(tokens('12.00',box(30,30)))
        for t in ('012.00','12,00','-12.00','+12.00','12','12:00','12.00%'):
            self.assertEqual(len(match(p,list(tokens(t,box(30,30))))),0)
        self.assertEqual([t for t,*_ in units('A007 -25 +01 12% 100ML 1,234.56')],['a007','-25','+01','12%','100ml','1,234.56'])
    def test_partial_annotations_for_grand_total(self):
        ref={'kind':'cord','words':[
            dict(box=box(20,20),text='Tax',role='key',group=0,category='sub_total.tax_price'),
            dict(box=box(60,20),text='5.00',role='value',group=0,category='sub_total.tax_price'),
            dict(box=box(60,42),text='25.00',role='value',group=1,category='total.total_price')]}
        def side(price):return dict(lines=[[20,'TAX',.94],[20,'5.00',.95],[42,price,.98]],
                   geometry=[box(20,20),box(60,20),box(60,42)],picked='v6',ms=1)
        row=dict(legacy=side('5.00'),new=side('25.00'),file='cord_x.png')
        report=evaluate({'cord_x.png':ref},[row])
        self.assertEqual(report['summary']['prices']['n'],2)
        self.assertEqual(report['summary']['totals']['gained'],1)
        self.assertEqual(report['summary']['tokens']['after'],3)
        with self.assertRaises(ValueError):evaluate({'cord_x.png':ref},[row,row])
    def test_correct_count_hides_a_pair_of_opposite_changes(self):
        r=retention(['x 42 35 14'],[('42 35',)],[('42 14',)],r'\d+')
        self.assertEqual(r['before'],r['after'])
        self.assertEqual(r['gained'],1)
        self.assertEqual(r['lost'],1)

if __name__=='__main__':unittest.main()
