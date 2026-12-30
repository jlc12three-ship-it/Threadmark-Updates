import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from scout import discover,mask,overlap,spans
# Both views locate an actual overlap in an independently supported handoff.
turns=[(0,2,'a'),(2.2,5,'b')];activity=[(0,5)]
calls=[]
def view(start,length):
    calls.append((start,length))
    return [(0,2.35,'first'),(1.95,5,'different-local-id')]
old,new,sites=discover(turns,activity,5,view)
assert not old.any() and new.sum()==8 and len(calls)==2 and len(sites)==1
# One detector alone must not add events.
counter=[0]
def inconsistent(start,length):
    counter[0]+=1
    return view(start,length) if counter[0]==1 else [(0,5,'solo')]
assert not discover(turns,activity,5,inconsistent)[1].any()
assert not discover([(0,5,'only')],activity,5,view)[1].any()
assert not discover(turns,[(0,1.5),(2.7,5)],5,view)[1].any()
# Deduplicate overlapping rows from the same native voice.
assert not overlap([(0,3,'a'),(1,4,'a')],100).any()
print('PASS anonymous dual-view overlap scout, solo and silence vetoes')
