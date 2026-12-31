import unittest,sys,re
from pathlib import Path
from types import SimpleNamespace
import numpy as np
sys.modules["rapid_backend"]=SimpleNamespace(lexical=lambda x:re.findall(r"[^\W_]+",x.casefold()))
from local_gap import propose
from gain import balance
def w(x,a,b,p=.90):return dict(text=x,start=a,end=b,probability=p)
class Recovery(unittest.TestCase):
    def test_corroborated(self):
        existing=[w("before",0,.4),w("after",3,3.4)]
        before=[dict(x) for x in existing]
        added=propose(existing,[w("yes",1,1.4)],[w("yes",1.03,1.43)],(.5,2.8),[(.6,2.5)])
        self.assertEqual([x["text"].strip() for x in added],["yes"])
        self.assertTrue(added[0]["check_text"]);self.assertEqual(existing,before)
    def test_competing(self):
        self.assertEqual(propose([],[w("yes",1,1.4)],[w("no",1.03,1.43)],(.5,2.8),[(.6,2.5)]),[])
    def test_silence(self):
        self.assertEqual(propose([],[w("yes",1,1.4)],[w("yes",1,1.4)],(.5,2.8),[(2,3)]),[])
    def test_no_duplicate(self):
        self.assertEqual(propose([w("yes",1,1.4)],[w("yes",1,1.4)],[w("yes",1,1.4)],(.5,2.8),[(0,3)]),[])
    def test_time_drift(self):
        self.assertEqual(propose([],[w("yes",1,1.4)],[w("yes",1.6,2.)],(.5,2.8),[(0,3)]),[])
    def test_low_confidence(self):
        self.assertEqual(propose([],[w("yes",1,1.4,.4)],[w("yes",1,1.4)],(.5,2.8),[(0,3)]),[])
    def test_gain_clock(self):
        x=np.sin(np.arange(80_000)*.03).astype("f4")*.01;x[40_000:]*=20
        y=balance(x);self.assertEqual(len(x),len(y));self.assertTrue(np.isfinite(y).all());self.assertLessEqual(float(np.max(np.abs(y))),.981)
        self.assertTrue(np.array_equal(balance(np.zeros(80_000,dtype="f4")),np.zeros(80_000,dtype="f4")))
if __name__=="__main__":unittest.main()
