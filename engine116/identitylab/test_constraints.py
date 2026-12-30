import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
import numpy as np
from constraints import resolve
# Strong group A, strong group B, overlapping unresolved pair previously A.
turns=[dict(start=a,end=b,speaker=k) for a,b,k in [(0,2,0),(2,4,1),(4,6,2),(6,8,3),(9,12,4),(10,13,5)]]
labels=[dict(t,speaker=k) for t,k in zip(turns,[0,0,1,1,0,0])]
v=np.array([[1,0],[1,.04],[0,1],[.04,1],[1,.02],[.25,.96]],dtype='f4')
v/=np.linalg.norm(v,axis=1,keepdims=True)
out,info=resolve(turns,labels,np.arange(6),v)
assert info==dict(conflicts=1,moved=1),info
assert out[4]['speaker']==0 and out[5]['speaker']==1 and out[5]['voice_review']
assert labels[5]['speaker']==0
# Same native track is not independent, and high acoustic similarity is
# not sufficient evidence of two voices.
same=[dict(t) for t in turns];same[5]['speaker']=same[4]['speaker']
assert resolve(same,labels,np.arange(6),v)[1]['moved']==0
v[5]=v[4]
assert resolve(turns,labels,np.arange(6),v)[1]['moved']==0
print('PASS temporal conflict safety, independent stable profiles, no new labels')
