import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from anchor_gap import anchored_fill,RATE
import numpy as np
def w(t,a,b,p=.9):return dict(text=t,start=a,end=b,probability=p)
old=[w('start',0,1),w('one',5,5.3),w('two',5.4,5.8),w('three',9,9.4),w('four',9.5,9.9),w('end',19,20)]
new=[old[1],old[2],w('extra',6.3,7.2),w('speech',7.3,8.5),old[3],old[4]]
x=np.arange(24*RATE,dtype='f4')/RATE
def dec(clip):
    t=float(clip[0]);return [dict(v,start=v['start']-t,end=v['end']-t) for v in new]
def f(read=dec):return anchored_fill(x,0,24,old,[(5.8,9.)],[(5.8,9.)],read,lambda s:s.lower().split(),lambda rows,_: [] if len(rows)>len(old) else [(5.8,9.)])
ans=f();assert ans and len(ans)==8
assert all(any(o is r for r in ans) for o in old)
assert sum(bool(r.get('check_text')) for r in ans)==2
assert f(lambda c:dec(c)[1:]) is None
assert f(lambda c:[dict(r,probability=.5) for r in dec(c)]) is None
assert f(lambda c:[dict(r,start=r['start']+1,end=r['end']+1) for r in dec(c)]) is None
print('PASS two-sided anchors, exact originals, independent timestamps, confidence and coverage')
