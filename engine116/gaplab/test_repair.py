import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
import numpy as np
from repair import recover,RATE
def w(t,a,b,p=.9):return dict(text=t,start=a,end=b,probability=p)
audio=np.linspace(0,.01,12*RATE,dtype='f4')
orig=[w('before',3,3.5),w('after',6.5,7)]
truth=orig[:1]+[w('new',3.9,4.8),w('words',4.9,6)]+orig[1:]
def decode(clip,shift=0):
    i=round(float(clip[0])/.01*(len(audio)-1))/RATE
    return [dict(t,start=t['start']-i+shift,end=t['end']-i+shift) for t in truth]
def go(read=decode,gap=(3.6,6.3),old=orig):
    return recover(audio,0,12,old,[gap],[(3.6,6.3)],read,lambda s:s.strip().lower().split(),lambda rows,live: [] if len(rows)>len(old) else [gap])
out=go()
assert out is not None and len(out)==4
assert out[0] is orig[0] and out[-1] is orig[-1]
assert all(row.get('check_text') for row in out[1:3])
assert go(lambda x:decode(x,shift=.4)) is None
assert go(gap=(3.5,10)) is None
assert go(old=[]) is None
def unstable(clip):
    rows=decode(clip)
    if len(clip)>0 and float(clip[0])<.0017:rows[1]['text']='wrong'
    return rows
assert go(unstable) is None
print('PASS exact original-word preservation, anchors, consensus, bounds, shifted timing and rejection')
