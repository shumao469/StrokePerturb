"""Reproduce all three source-held-out fits and the four-variable linear reference."""
from pathlib import Path
import argparse, sys, numpy as np, pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from strokeperturb import target_reliability as tr
import json
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('input_dir',type=Path,help='Local directory containing combined.csv, choices.json and predictions.csv')
P=parser.parse_args().input_dir
data=pd.read_csv(P/'combined.csv')
records=[]
for choice in json.loads((P/'choices.json').read_text()):
    block=choice['block']
    train=data[data.block!=block].copy()
    test=data[data.block==block].copy()
    assert set(train.source).isdisjoint(test.source)
    groups=train.groupby('target')
    n=groups.size()
    test=test[test.target.isin(n.index[n>=2])]
    f=tr.fit(train.x,train.y,train.target,train.source,scale='mean-log1p-CP10K')
    test['pred']=tr.predict(f,test.x,test.target,test.source,scale='mean-log1p-CP10K')
    count=groups.x.transform('size')
    good=count>=3
    ybar=(groups.y.transform('sum')-train.y)/(count-1)
    xbar=(groups.x.transform('sum')-train.x)/(count-1)
    A=np.column_stack([ybar,train.x,xbar,count-1])[good]
    lookup=groups[['x','y']].mean().loc[test.target]
    Q=np.column_stack([lookup.y,test.x,lookup.x,n.loc[test.target]])
    y=train.y[good].to_numpy()
    w=1/count[good].to_numpy();w/=w.mean()
    mu=np.average(A,axis=0,weights=w);sd=np.sqrt(np.average((A-mu)**2,axis=0,weights=w))
    A=(A-mu)/sd;Q=(Q-mu)/sd
    alpha=float(choice['choices']['full_linear'].split('/')[-1])
    beta=np.linalg.solve((A.T*w)@A+alpha*np.eye(4),(A.T*w)@(y-np.average(y,weights=w)))
    test['ref']=np.average(y,weights=w)+Q@beta
    records.append(test)
z=pd.concat(records).merge(pd.read_csv(P/'predictions.csv')[['row','candidate','full_linear']],on='row',validate='one_to_one')
assert len(z)==1140
assert np.allclose(z.pred,z.candidate,rtol=0,atol=1e-12) and np.allclose(z.ref,z.full_linear,rtol=0,atol=1e-12)
for block,a in [*z.groupby('block'),('Pooled',z)]:
    mse=(a[['pred','ref']].sub(a.y,axis=0)**2).groupby(a.target).mean().mean()
    print(block,len(a),mse.pred,mse.ref,100*(1-mse.pred/mse.ref))
