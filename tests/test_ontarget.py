import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from strokeperturb.ontarget import fit, predict


class OnTargetTests(unittest.TestCase):
    def setUp(self):
        self.x = np.array([0.1, 0.2, 0.7, 1.1, 1.3, 2.0])
        self.y = np.array([-.03, -.09, -.2, -.4, -.3, -.6])
        self.t = ['a', 'a', 'b', 'c', 'd', 'd']

    def test_against_independent_equations(self):
        counts = {t:self.t.count(t) for t in self.t}
        w = np.array([1/counts[t] for t in self.t]); w /= w.mean()
        mean=np.average(self.x,weights=w);sd=np.sqrt(np.average((self.x-mean)**2,weights=w))
        z=(self.x-mean)/sd;q=(np.array([.3,1.5])-mean)/sd
        design=np.column_stack([np.ones(len(z)),z])*np.sqrt(w[:,None])
        coef=np.linalg.lstsq(np.vstack([design,[0,np.sqrt(2)]]),np.r_[self.y*np.sqrt(w),0],rcond=None)[0]
        model = fit(self.x, self.y, self.t, scale='example', alpha=2)
        self.assertTrue(np.allclose(predict(model, [.3,1.5], scale='example'),coef[0]+coef[1]*q,atol=1e-12,rtol=0))
        k=np.exp(-.7*(z[:,None]-z[None,:])**2);mu=np.average(self.y,weights=w)
        expected = mu + np.exp(-.7*(q[:,None]-z[None,:])**2)@np.linalg.solve(k+2*np.diag(1/w),self.y-mu)
        model = fit(self.x,self.y,self.t,scale='example',method='rbf',alpha=2,gamma=.7)
        self.assertTrue(np.allclose(predict(model,[.3,1.5],scale='example'),expected,atol=1e-12,rtol=0))

    def test_rejects_invalid_and_mismatched_scale(self):
        with self.assertRaises(ValueError): fit(self.x,self.y,self.t,scale='',alpha=1)
        with self.assertRaises(ValueError): fit(self.x,self.y,self.t,scale='s',alpha=0)
        m=fit(self.x,self.y,self.t,scale='s')
        with self.assertRaises(ValueError): predict(m,[.2],scale='other')

    def test_cli_roundtrip_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp); tr=d/'train.csv'; q=d/'query.csv'; model=d/'model.json'; out=d/'out.csv'
            with tr.open('w',newline='') as f:
                w=csv.writer(f);w.writerow(['target','x','y']);w.writerows(zip(self.t,self.x,self.y))
            q.write_text('id,x\na,0.3\nb,1.5\n',encoding='utf8')
            cmd=[sys.executable,'-m','strokeperturb.ontarget']
            subprocess.run(cmd+['fit',str(tr),str(model),'--method','rbf','--scale','s'],check=True)
            subprocess.run(cmd+['predict',str(model),str(q),str(out),'--scale','s'],check=True)
            with out.open(newline='') as f: rows=list(csv.DictReader(f))
            self.assertEqual([r['id'] for r in rows],['a','b'])
            self.assertTrue(np.allclose([float(r['predicted_change']) for r in rows],predict(json.loads(model.read_text()),[.3,1.5],scale='s')))
            self.assertNotEqual(subprocess.run(cmd+['predict',str(model),str(q),str(out),'--scale','s'],capture_output=True).returncode,0)


if __name__ == '__main__':
    unittest.main()
