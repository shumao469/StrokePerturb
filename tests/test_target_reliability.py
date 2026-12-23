import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from strokeperturb import target_reliability as tr
from strokeperturb import target_pooling as tp


class TargetTransfer(unittest.TestCase):
    def setUp(self):
        self.x = [1.,1.,1.,1.,0.2]
        self.y = [-.1,-.2,-.5,-.6,-.07]
        self.t = ['a','a','b','b','c']
        self.m = ['m1','m2','m1','m2','m1']
        self.model = tr.fit(self.x,self.y,self.t,self.m,scale='test')

    def test_analytic_result(self):
        # residual means +.2 and -.2, sample variances .005, two animals per target
        self.assertAlmostEqual(self.model['beta'],-.35)
        self.assertAlmostEqual(self.model['noise'],.005)
        self.assertAlmostEqual(self.model['between'],.0375)
        v = tr.predict(self.model,[.8],['a'],['m3'],scale='test')
        self.assertAlmostEqual(v[0],.8*(-.35+.2*.075/.08))

    def test_rejects_training_mouse_single_support_and_bad_scale(self):
        for t,m,scale in [('a','m1','test'),('c','m3','test'),('unknown','m3','test'),('a','m3','other')]:
            with self.assertRaises(ValueError):
                tr.predict(self.model,[1.],[t],[m],scale=scale)
        with self.assertRaises(ValueError):
            tr.fit([1,1],[0,0],['a','a'],['m','m'],scale='test')

    def test_invariance_and_finite(self):
        model = tr.fit(self.x[::-1],self.y[::-1],self.t[::-1],self.m[::-1],scale='test')
        self.assertTrue(np.allclose(tr.predict(model,[1.,0.],['b','a'],['m3','m3'],scale='test'),
                                    [(-.35-.2*.075/.08),0.]))
        with self.assertRaises(ValueError):
            tr.predict(model,[float('nan')],['a'],['m3'],scale='test')
        with self.assertRaises(ValueError):
            tr.fit([-1,1],[0,0],['a','a'],['m1','m2'],scale='test')

    def test_zero_between_and_pool(self):
        same = tr.fit([1.,1.],[-.25,-.25],['a','a'],['m1','m2'],scale='test')
        self.assertEqual(tr.predict(same,[1.],['a'],['m3'],scale='test')[0],-.25)
        m=tp.fit_pool(self.x,self.y,self.t,self.m,[.1]*5,scale='test')
        z=tp.predict_pool(m,[1],['a'],['m3'],scale='test',prior=2,relative=False,variable_noise=False)
        self.assertAlmostEqual(z[0],-.25)

    def test_csv_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp);data=d/'train.csv';q=d/'q.csv';m=d/'model.json';out=d/'output.csv'
            with data.open('w',newline='') as f:
                w=csv.writer(f);w.writerow(['mouse','target','x','y'])
                w.writerows(zip(self.m,self.t,self.x,self.y))
            q.write_text('mouse,target,x\nm3,a,0.8\n',encoding='utf8')
            cmd=[sys.executable,'-B','-m','strokeperturb.repeated_target']
            subprocess.run(cmd+['fit',str(data),str(m),'--scale','test'],check=True)
            pred=cmd+['predict',str(m),str(q),str(out),'--scale','test']
            subprocess.run(pred,check=True)
            with out.open(newline='') as f: row=next(csv.DictReader(f))
            self.assertEqual(row['support_mice'],'2')
            self.assertAlmostEqual(float(row['predicted_change']),-.13)
            self.assertNotEqual(subprocess.run(pred,capture_output=True).returncode,0)


if __name__ == '__main__':
    unittest.main()
