"""Reference-informed diagnostic only: union coverage from captured acoustic
observations. Never selects, edits or generates automatic transcript text.
Different runner outputs can have differing anonymous speaker IDs; map each
using exclusive lexical matches solely in this scoring script.
"""
from pathlib import Path
import sys,json
from collections import defaultdict,Counter
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/p) for p in ('engine123','engine122','engine121','engine120')]
from evidence124 import load_logs,timed_pairs,exclusive_map
from evidence_joint129 import clustered
from scoring import reference_rows,hypothesis_rows,overlapping
from fusion import doc

def reference_map(a,b):
    # Link only equality classes that appear in the SAME known reference.
    # No attempt to align arbitrary hypothesis-only tokens across captures.
    x=sorted(reference_rows(a['ref']),key=lambda q:(q[1],q[3],q[2]))
    y=sorted(reference_rows(b['ref']),key=lambda q:(q[1],q[3],q[2]))
    if len(x)!=len(y):raise ValueError('reference length changed')
    ret={}
    for q,r in zip(x,y):
        if q[1:]!=r[1:]:raise ValueError('reference coordinates changed')
        if r[0] in ret and ret[r[0]]!=q[0]:raise ValueError('inconsistent equality classes')
        ret[r[0]]=q[0]
    return ret

def union(case,records):
    a=records[0][1];rr=sorted(reference_rows(a['ref']),key=lambda q:(q[1],q[3]));flags=overlapping(rr)
    ref=[r for r,flag in zip(rr,flags) if flag];rows=[]
    for run,e in records:
        mp=reference_map(a,e)
        ref2=sorted(reference_rows(e['ref']),key=lambda q:(q[1],q[3]));base=hypothesis_rows(doc(e['base'],e['turns']))
        identity=exclusive_map(ref2,base)
        for name,v in [('base',dict(words=e['base'],turns=e['turns']))]+list(e['views'].items()):
            for token,s,z,who in hypothesis_rows(doc(v['words'],v['turns'])):
                if token not in mp:continue
                # Reference identity purely for diagnostic matching,
                # never included in learned speaker/lexical candidates.
                rows.append((mp[token],s,z,identity.get(who,'unknown'),run+'-'+name))
    ident={r[3]:r[3] for r in ref}
    loose=[q[:4] for q in rows]
    return dict(case=case,captures=len(records),reference=len(ref),looseLexical=len(timed_pairs(ref,loose)),
                looseSpeaker=len(timed_pairs(ref,loose,ident)),
                dedup={str(d):clustered(ref,rows,ident,d) for d in (.12,.18,.24)})
if __name__=='__main__':
    folder=Path(__file__).resolve().parent/'evidence';by=defaultdict(list)
    for run in ('packed125','harmonic126','pairlearn131','precondition134','dilation136','singlepass138'):
        paths=sorted(folder.glob(run+'-*.log'))
        if paths:
            for c,e in load_logs(paths).items():by[c].append((run,e))
    for c,r in sorted(by.items()):print('UNION142_DIAGNOSTIC',json.dumps(union(c,r)),flush=True)
