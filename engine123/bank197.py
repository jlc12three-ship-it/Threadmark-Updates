"""Conservative multi-exemplar recording-local speaker ID rescue.
Baseline accepted assignments remain immutable. Only previously rejected
two-source windows can be rescued, using real clean native-detected speech.
No words or reference labels enter similarity or identity.
"""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/p) for p in ('engine123','engine122','engine121','engine120')]
import numpy as np
from packed_target_plan import intervals,FRAME,SR
from posterior158 import checked
def unit(a):
    a=np.asarray(a,np.float32);return a/max(1e-8,float(np.linalg.norm(a)))
def profile_bank(model,audio,turns,raw,labels,m,base):
    from overlap124 import embed
    p=checked(raw,len(audio),turns);n=m.shape[1];p=np.pad(p,((0,max(0,2*n-len(p))),(0,0)))[:2*n].reshape(n,2,p.shape[1]).mean(axis=1)
    out={}
    for i,who in enumerate(labels):
        other=np.max(np.delete(p,who,axis=1),axis=1)
        exclusive=m[i]&(m.sum(axis=0)==1)&(p[:,who]>=.65)&(other<=.25)
        possible=[]
        for l,r in intervals(exclusive):
            l+=3;r-=3
            # Up to 1.5s contiguous, nonoverlapping source samples.
            for a in range(l,r,75):
                b=min(a+75,r)
                if b-a>=40:possible.append((a,b,float(np.mean(p[a:b,who]-other[a:b]))))
        # Start with best confidence-duration and then spread over the
        # timeline. At most five extra examples per known voice.
        chosen=[];possible.sort(key=lambda q:(-q[2],-(q[1]-q[0]),q[0]))
        while possible and len(chosen)<5:
            if not chosen:j=0
            else:
                j=max(range(len(possible)),key=lambda k:((.5+.5*possible[k][2])*min(1.,min(abs(possible[k][0]-a) for a,b,c in chosen)/250),-possible[k][0]))
            chosen.append(possible.pop(j))
        rows=[]
        for a,b,c in chosen:
            v=embed(model,audio[a*FRAME:b*FRAME])
            if v is not None:rows.append(((a+b)*FRAME/(2*SR),v))
        if len(rows)>=2:out[who]=rows
    # Reject samples whose own identity is contradicted by independently
    # enrolled recording-local centroids. Do not force unknown identities.
    safe={}
    for who,rows in out.items():
        if who not in base:continue
        others=[v for k,v in base.items() if k!=who]
        keep=[(t,v) for t,v in rows if float(v@base[who])>=.25 and (not others or float(v@base[who])-max(float(v@o) for o in others)>=.04)]
        if len(keep)>=2:safe[who]=keep
    return safe
def bank_score(v,bank,t,centroid):
    if v is None or len(bank)<2:return None
    sims=np.array([float(v@q) for _,q in bank]);near=min(range(len(bank)),key=lambda j:abs(bank[j][0]-t))
    top=float(np.mean(np.sort(sims)[-min(2,len(sims)):]))
    # Multi-instance score requires more than one favorable example.
    return .55*top+.25*float(v@centroid)+.20*float(sims[near])
def permutation(sim,local,correlation):
    s=np.asarray(sim,float);e=np.asarray(local,float)
    if s.shape!=(2,2) or e.shape!=(2,2) or not np.isfinite(s).all() or correlation>.75:return None
    picks=[]
    for p in ((0,1),(1,0)):
        margins=[s[i,p[i]]-s[1-i,p[i]] for i in (0,1)]
        # Each isolated source must favor its claimed identity and match
        # at least two recording examples. No single-source forcing.
        if any(s[i,p[i]]<.32 or margins[i]<.09 for i in (0,1)):continue
        if any(e[i,p[i]]-e[i,1-p[i]]<-.20 for i in (0,1)):continue
        total=sum(s[i,p[i]]+.08*e[i,p[i]] for i in (0,1))
        reverse=sum(s[i,1-p[i]]+.08*e[i,1-p[i]] for i in (0,1))
        if total-reverse>=.18:picks.append(p)
    return picks[0] if len(picks)==1 else None
def rescue(model,z,local,labels,pair,profiles,bank,t):
    from overlap124 import embed
    if not all(w in bank and w in profiles for w in pair):return None
    ix=[labels.index(w) for w in pair];total=local.sum(axis=0);co=local[ix[0]]&local[ix[1]]
    if co.sum()<.08*SR:return None
    a,b=[np.asarray(v[co],np.float64) for v in z];a-=a.mean();b-=b.mean()
    corr=abs(float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)+1e-12)))
    # Both identities are evaluated on exactly the SAME sample mask for
    # each candidate source, unlike per-target masked similarity.
    # Prefer the actual overlap; for short events use their local context.
    use=co if co.sum()>=.55*SR else (local[ix[0]]|local[ix[1]])
    vecs=[embed(model,src[use]) for src in z]
    if any(x is None for x in vecs):return None
    sim=np.array([[bank_score(v,bank[w],t,profiles[w]) for v in vecs] for w in pair])
    local_score=np.zeros((2,2),np.float64)
    for i,k in enumerate(ix):
        solo=local[k]&(total==1)
        if solo.sum()>=.12*SR:
            e=np.mean(z[:,solo]**2,axis=1)+1e-10
            local_score[i]=np.clip(np.log(e/np.mean(e)),-2.,1.)
    return permutation(sim,local_score,corr)
def test():
    assert permutation([[.7,.2],[.1,.8]],[[.4,-.4],[-.4,.4]],.1)==(0,1)
    assert permutation([[.2,.7],[.8,.1]],[[-.4,.4],[.4,-.4]],.1)==(1,0)
    assert permutation([[.7,.6],[.65,.66]],[[0,0],[0,0]],.1) is None
    assert permutation([[.7,.2],[.1,.8]],[[.4,-.4],[-.4,.4]],.9) is None
    assert permutation([[.7,.2],[.1,.8]],[[-.4,.4],[.4,-.4]],.1) is None
    b=[(0.,np.array([1.,0.])),(2.,np.array([.8,.6]))]
    assert bank_score(np.array([1.,0.]),b,0.,np.array([1.,0.]))>bank_score(np.array([0.,1.]),b,0.,np.array([1.,0.]))
    print('BANK197_TESTS_PASS',flush=True)
if __name__=='__main__':test()
