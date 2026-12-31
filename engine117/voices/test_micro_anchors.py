from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent))
import numpy as np
from micro_anchors import bank_candidates,decision,apply_slices,RATE
turns=[dict(start=i*2.,end=i*2.+1.2,speaker=2) for i in range(5)]
labs=[dict(t,speaker=None) for t in turns]
regions=[[(round(t['start']*RATE),round(t['end']*RATE))] for t in turns]
banks=bank_candidates(turns,labs,regions)
assert len(banks)==1 and len(banks[0][1])==2
ids=[i for bank in banks[0][1] for i,_ in bank];assert len(ids)==len(set(ids))
profiles={0:np.array([1.,0.,0.]),1:np.array([0.,1.,0.])}
assert decision(np.array([[.95,.2,0.],[.99,.1,0.]]),profiles)==('known',0)
assert decision(np.array([[1.,0.,0.],[0.,1.,0.]]),profiles) is None
assert decision(np.array([[0.,0.,1.],[0.,0.,1.],[0.,0.,1.]]),profiles,novel=True)==('new',None)
assert decision(np.array([[0.,0.,1.],[0.,0.,1.]]),profiles,novel=True) is None
out=apply_slices(labs,{0:[(.1,.9,1)]})
assert out[1]['speaker']==1 and out[0]['speaker'] is None and out[2]['speaker'] is None
assert labs[0]['speaker'] is None and all(t['speaker'] is None for t in out[3:])
print('PASS disjoint fragment banks, same-identity consensus, unknown-only slices, new identity three-bank gate')
