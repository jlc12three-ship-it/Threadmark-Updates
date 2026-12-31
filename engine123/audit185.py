"""Aggregate-only diagnosis of actual unresolved overlap after hypotheses freeze.
Uses the identical chronological reference/tokenization and one-to-one
time lexical matching as overlap_metrics124. Never feed these outputs
back into the current recording's decoding, candidate selection or fusion.
"""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/p) for p in ('engine123','engine122','engine121','engine120')]
from collections import defaultdict,Counter
import numpy as np
from scipy.optimize import linear_sum_assignment
from scoring import reference_rows,hypothesis_rows,overlapping
from fusion import doc
def rows(words,turns):
    return sorted(hypothesis_rows(doc(words,turns)),key=lambda q:(q[1],q[3]))
def match(ref,hyp,mapping=None,attributed=False):
    rby=defaultdict(list);hby=defaultdict(list)
    for i,r in enumerate(ref):rby[r[0]].append(i)
    for j,h in enumerate(hyp):hby[h[0]].append(j)
    pairs={}
    for token,ii in rby.items():
        jj=hby.get(token,[])
        if not jj:continue
        d=np.array([[abs(ref[i][1]-hyp[j][1]) if abs(ref[i][1]-hyp[j][1])<=.60 and (not attributed or ref[i][3]==mapping.get(hyp[j][3])) else 100. for j in jj] for i in ii])
        a,b=linear_sum_assignment(d)
        for x,y in zip(a,b):
            if d[x,y]<100:pairs[ii[x]]=jj[y]
    return pairs
def identity_map(rr,hh,pairs,ov):
    ra=sorted({q[3] for q in rr});ha=sorted({q[3] for q in hh if q[3].startswith('Speaker ')})
    matrix=np.zeros((len(ra),len(ha)),int)
    for i,j in pairs.items():
        if not ov[i] and hh[j][3] in ha:matrix[ra.index(rr[i][3]),ha.index(hh[j][3])]+=1
    if not matrix.size:return {}
    a,b=linear_sum_assignment(matrix,maximize=True)
    return {ha[y]:ra[x] for x,y in zip(a,b) if matrix[x,y]>0}
def covered(r,cores,mapping):
    _,a,b,who=r
    return any(mapping.get('Speaker '+str(s+1))==who and min(b,h)-max(a,l)>=min(.03,(b-a)*.35) for l,h,s in cores)
def audit(ref,final,turns,route_candidates,route_cores):
    """route_cores: actual completed (seconds start, end, anonymous ID).
    route_candidates: actual native decoded, not reference-injected, words.
    Compute aggregate bins, no strings or times returned.
    """
    rr=sorted(reference_rows(ref),key=lambda q:(q[1],q[3]));hh=rows(final,turns);ov=overlapping(rr)
    pairs=match(rr,hh);mapping=identity_map(rr,hh,pairs,ov)
    # Candidate observations assigned one-to-one within each acoustic
    # route; independent routes may corroborate the same reference token.
    route_rows={k:rows(v,turns) for k,v in route_candidates.items()}
    exact={k:match(rr,v,mapping,True) for k,v in route_rows.items()}
    lexical={k:match(rr,v) for k,v in route_rows.items()}
    c=Counter();per=defaultdict(Counter)
    for i,r in enumerate(rr):
        if not ov[i]:continue
        token,a,b,who=r;j=pairs.get(i)
        good=j is not None and who==mapping.get(hh[j][3])
        c['referenceOverlap']+=1;c['correctOverlap']+=int(good)
        if good:continue
        c['missedOverlap']+=1
        native={q['speaker'] for q in turns if min(q['end'],b)-max(q['start'],a)>=min(.03,(b-a)*.35)}
        detected=len(native)>=2 and any(mapping.get('Speaker '+str(k+1))==who for k in native)
        routes=[k for k,v in route_cores.items() if covered(r,v,mapping)]
        observed=[k for k,v in exact.items() if i in v]
        wrong=[k for k,v in lexical.items() if i in v and i not in exact[k]]
        for k in route_cores:
            per[k]['missedInCompletedTargetCore']+=int(k in routes)
            per[k]['correctCandidateObserved']+=int(k in observed)
            per[k]['sameWordWrongSpeakerCandidate']+=int(k in wrong)
        # Disjoint first-failure classification. A correct observed word
        # missing from final may be fusion OR the one-to-one final match.
        if observed:reason='observedCorrectCandidateMissingInFinal'
        elif not detected:reason='correctTargetActivityMissing'
        elif not routes:reason='targetActivityButNoCompletedCore'
        elif wrong or j is not None:reason='completedCoreLexicalButNotSpeaker'
        else:reason='completedCoreNoCorrectLexicalCandidate'
        c[reason]+=1
        c['anyCompletedCore']+=int(bool(routes));c['anyCorrectCandidateObserved']+=int(bool(observed))
    keys=('observedCorrectCandidateMissingInFinal','correctTargetActivityMissing','targetActivityButNoCompletedCore','completedCoreLexicalButNotSpeaker','completedCoreNoCorrectLexicalCandidate')
    assert sum(c[k] for k in keys)==c['missedOverlap']
    return dict(bins=dict(c),perRoute={k:dict(v) for k,v in per.items()})
def test():
    rr=[('yes',1.,1.2,'A'),('yes',1.3,1.5,'B')]
    hh=[('yes',1.31,1.50,'Speaker 1'),('yes',1.01,1.2,'Speaker 2')]
    assert match(rr,hh)=={0:1,1:0}
    assert match(rr,hh,{'Speaker 1':'A','Speaker 2':'B'},True)=={0:0,1:1}
    assert covered(rr[0],[(.9,1.1,0)],{'Speaker 1':'A'})
    assert not covered(rr[0],[(.9,1.1,1)],{'Speaker 1':'A','Speaker 2':'B'})
    assert not covered(rr[0],[(1.3,1.5,0)],{'Speaker 1':'A'})
    print('AUDIT185_UNIT_TESTS_PASS',flush=True)
if __name__=='__main__':test()
