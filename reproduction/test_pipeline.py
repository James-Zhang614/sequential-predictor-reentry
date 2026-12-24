from pathlib import Path
import unittest
import numpy as np
import pandas as pd
from rolling_lasso import best,forecast,predict_window
from sequential_test import Monitor,Gate,log_k,log_s
from report import compare


class Pipeline(unittest.TestCase):
    def test_no_lookahead(self):
        r=np.random.default_rng(811)
        idx=pd.period_range('2000-01',periods=185,freq='M')
        x=pd.DataFrame(r.normal(size=(185,102)),index=idx)
        y=pd.Series(r.normal(size=185),index=idx)
        a=forecast(x,y,'toy')
        y.iloc[-1]+=100
        x.iloc[-1]*=500
        b=forecast(x,y,'toy')
        self.assertEqual(len(a),4)
        pd.testing.assert_frame_equal(a.drop(columns=['e','y']),b.drop(columns=['e','y']))
        self.assertNotEqual(a.e.iloc[-1],b.e.iloc[-1])

    def test_entry_and_ties(self):
        z=np.random.default_rng(45).normal(size=(121,100))
        z[0,0]=np.nan
        self.assertIsNone(predict_window(z,z[1:,1]))
        self.assertEqual(best(np.ones((60,5))),4)

    def test_ledger_and_renewal(self):
        self.assertEqual(log_k(-2.),np.log(.5))
        self.assertAlmostEqual(log_s(.5),np.log1p(np.tanh(.5)))
        g=Gate(1,.05)
        self.assertFalse(g.update(0.,0.,1.5))
        m=Monitor(cap=.4,expiry=9)
        for _ in range(80):
            m.update(2.,1.,1.)
            self.assertTrue(0<=m.weight<=.4)
            if m.weight>0:
                break
        self.assertGreater(m.weight,0)
        for _ in range(9):
            m.update(0.,0.,0.)
        self.assertEqual(m.weight,0)
        self.assertEqual(m.state,'WATCHING')
        for _ in range(80):
            m.update(-2.,1.,1.)
        self.assertEqual(m.state,'STOPPED')
        self.assertEqual(m.update(100.,1.,1.),0.)

    def test_saved_results(self):
        out=Path(__file__).resolve().parent/'results'
        frames=[pd.read_csv(out/f'table{n}.csv',index_col=ix) for n,ix in [(1,0),(9,[0,1]),(10,[0,1])]]
        check=compare(*frames)
        self.assertEqual(len(check),250)
        self.assertTrue(check.match.all(),str(check[~check.match]))


if __name__=='__main__':
    unittest.main()
