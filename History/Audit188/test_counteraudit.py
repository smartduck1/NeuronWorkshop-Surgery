import unittest
from wsp_counteraudit import changes
class Differences(unittest.TestCase):
    def test_duplicate_and_confusion(self):
        a=("1",(10,20,6,10,1,0,6))
        b=("1",(10,60,6,10,1,0,6))
        c=("7",b[1])
        out=changes([a,b],[a,a,c],[a,b])
        self.assertEqual(out["lost"],1)
        self.assertEqual(out["added_numbers"],2)
        self.assertEqual(out["numbers_unconfirmed"],2)
        self.assertEqual(out["removed_backed"],1)
    def test_found_exact_number(self):
        a=("01",(10,20,6,10,1,0,6))
        out=changes([], [a], [a])
        self.assertEqual((out["gained"],out["added_backed"],out["lost"]),(1,1,0))
