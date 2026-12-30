import sys, numpy as np
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace as NS
sys.path[:0]=[str(Path.cwd()/'engine'),str(Path.cwd())]
from speaker_count import _independent_groups, _confirm
from dominant_voice import _coherent,project
# Four separated voices, one sustained singleton. Acoustic proof required.
v=np.eye(4,dtype='f4')
indices=np.arange(7);labels=np.array([0,0,1,1,2,2,3])
turns=[dict(start=i*10,end=i*10+8,speaker=int(labels[i])) for i in indices]
regions=[[(i*10*16000,(i*10+8)*16000)] for i in indices]
vectors=v[labels]
proof=_independent_groups(turns,indices,vectors,labels,regions)
assert proof and len(proof[1])==1
with patch('refine_short_turns.embedding',side_effect=[v[3]]*3):
    assert _confirm(np.zeros(70*16000,dtype='f4'),None,v,3,6,proof[1][0][2],v[3])
with patch('refine_short_turns.embedding',side_effect=[v[3],v[2],v[3]]):
    assert not _confirm(np.zeros(70*16000,dtype='f4'),None,v,3,6,proof[1][0][2],v[3])
bad=[dict(t) for t in turns];bad[-1]['speaker']=2
assert _independent_groups(bad,indices,vectors,labels,regions) is None
# Two independent spaces validate a fragmented core. A rival view vetoes it.
first=np.stack([v[0]]*7+[v[1]])
second=np.stack([v[2]]*7+[v[3]])
tracks=[0,1,0,1,0,1,0,2]
assert _coherent(first,second,tracks,np.ones(8))
second[2:6]=np.array([v[0],v[1],v[0],v[1]])
assert _coherent(first,second,tracks,np.ones(8)) is None
words=[dict(text='word',start=i,end=i+.5,probability=.9) for i in range(10)]
names=[0]*6+[1,1,1,1]
words[-1]['overlap']=True
changed=project(words,names,dict(ranges=[(0,9.7)]))
assert changed==3 and names[-1]==1 and all(w.get('check_voice') for w in words[6:9])
print('PASS anchor count, singleton verification, rival veto, two-model proof and overlap protection')
