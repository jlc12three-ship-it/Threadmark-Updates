"""Bounded time-varying source permutation rescue for rejected pairs.
Only two existing speakers, independently verified local embeddings,
same real PCM clock and mixture conservation. No text/references involved.
This helper is research-only until a paired natural speech trial passes.
"""
import numpy as np
SR=16000
def confident_permutation(sim,correlation):
    s=np.asarray(sim,np.float64)
    if s.shape!=(2,2) or not np.isfinite(s).all() or correlation>.75:return None
    picks=[]
    for order in ((0,1),(1,0)):
        # compare each source against *both* identity profiles on the
        # same actual temporal samples. Both identities must be distinct.
        if all(s[i,order[i]]>=.32 and s[i,order[i]]-s[1-i,order[i]]>=.12 and s[i,order[i]]-s[i,1-order[i]]>=.08 for i in (0,1)):
            picks.append(order)
    return picks[0] if len(picks)==1 else None

def block_permutations(z,local,labels,pair,profiles,embed):
    n=len(z[0]);count=min(4,n//int(.75*SR))
    if count<2:return []
    co=local[labels.index(pair[0])]&local[labels.index(pair[1])]
    activity=local[labels.index(pair[0])]|local[labels.index(pair[1])]
    edges=np.linspace(0,n,count+1,dtype=int);rows=[]
    for a,b in zip(edges[:-1],edges[1:]):
        use=co[a:b]
        if use.sum()<int(.55*SR):use=activity[a:b]
        if use.sum()<int(.55*SR):rows.append((a,b,None));continue
        v=z[:,a:b][:,use];center=v-v.mean(axis=1,keepdims=True)
        corr=abs(float(center[0]@center[1]/(np.linalg.norm(center[0])*np.linalg.norm(center[1])+1e-12)))
        e=[embed(x) for x in v]
        if any(q is None for q in e):rows.append((a,b,None));continue
        score=np.array([[float(profiles[who]@q) for q in e] for who in pair])
        rows.append((a,b,confident_permutation(score,corr)))
    # Bridge uncertain blocks only if independently confirmed neighbors
    # agree. An uncertain edge or uncertain change is never forced.
    for i,(a,b,p) in enumerate(rows):
        if p is not None:continue
        left=next((q[2] for q in rows[:i][::-1] if q[2] is not None),None)
        right=next((q[2] for q in rows[i+1:] if q[2] is not None),None)
        if left is not None and left==right:rows[i]=(a,b,left)
    if any(p is None for _,_,p in rows):return []
    return rows

def stitch(z,rows,fade=320):
    z=np.asarray(z,np.float32)
    assert len(rows)>=2 and rows[0][0]==0 and rows[-1][1]==z.shape[1]
    assert all(a<b and p in ((0,1),(1,0)) for a,b,p in rows)
    assert all(a[1]==b[0] for a,b in zip(rows,rows[1:]))
    out=np.empty_like(z);switches=[]
    for a,b,p in rows:out[:,a:b]=z[list(p),a:b]
    for (a,b,p),(c,d,q) in zip(rows,rows[1:]):
        if p==q:continue
        # Blend only actual simultaneous original separated waveforms,
        # preserving their sum and exact time; never synthesize speech.
        l=max(a,b-fade);r=min(d,b+fade)
        w=np.linspace(0,1,r-l,dtype=np.float32)
        out[:,l:r]=(1-w[None])*z[list(p),l:r]+w[None]*z[list(q),l:r]
        switches.append(b)
    assert np.allclose(out.sum(axis=0),z.sum(axis=0),rtol=1e-5,atol=1e-6)
    assert np.isfinite(out).all()
    return out,switches

def rescue(z,local,labels,pair,profiles,embed):
    if not all(w in profiles for w in pair):return None
    rows=block_permutations(z,local,labels,pair,profiles,embed)
    if not rows or len({p for _,_,p in rows})<2:return None
    out,switches=stitch(z,rows)
    # Require at least one independently verified true permutation
    # switch; report boundaries so eventual candidate words near them
    # can be rejected. Independent full-stream re-verification is done
    # by the caller before any decode or use of this output.
    return out,switches

def safe_cores(cores,switches,guard=.15):
    """Subtract uncertain switch neighborhoods without changing clocks."""
    out=list(cores)
    for t in switches:
        result=[]
        for a,b in out:
            left=min(b,t-guard);right=max(a,t+guard)
            if a<left:result.append((a,left))
            if right<b:result.append((right,b))
        out=result
    return out

def safe_word(w,cores,switches,guard=.15):
    mid=(w['start']+w['end'])/2
    return any(a<=mid<b for a,b in cores) and all(w['end']<=t-guard or w['start']>=t+guard for t in switches)

def test():
    assert confident_permutation([[.8,.1],[.1,.8]],.1)==(0,1)
    assert confident_permutation([[.8,.1],[.1,.8]],.9) is None
    assert confident_permutation([[.8,.76],[.1,.8]],.1) is None
    t=np.arange(2*SR)/SR;a=np.sin(2*np.pi*220*t).astype(np.float32)*.1;b=np.sin(2*np.pi*370*t).astype(np.float32)*.1
    z=np.stack([np.r_[a[:SR],b[SR:]],np.r_[b[:SR],a[SR:]]])
    local=np.ones((2,len(t)),bool);profiles={0:np.array([1.,0.]),1:np.array([0.,1.])}
    def embed(v):
        f=np.fft.rfftfreq(len(v),1/SR);p=np.abs(np.fft.rfft(v))
        r=np.array([p[np.abs(f-220)<5].sum(),p[np.abs(f-370)<5].sum()])
        return r/max(1e-8,np.linalg.norm(r))
    out,switches=rescue(z,local,[0,1],[0,1],profiles,embed)
    assert switches==[SR] and np.allclose(out[0,:SR-320],a[:SR-320]) and np.allclose(out[0,SR+320:],a[SR+320:])
    assert np.allclose(out.sum(axis=0),a+b,atol=1e-6)
    assert rescue(np.stack([a,b]),local,[0,1],[0,1],profiles,embed) is None
    assert rescue(z,local,[0,1],[0,1],profiles,lambda v:np.array([.7,.7])) is None
    c=safe_cores([(0.,2.)],[1.]);assert c==[(0.,.85),(1.15,2.)]
    assert not safe_word(dict(start=.7,end=.95),c,[1.])
    assert safe_word(dict(start=1.2,end=1.4),c,[1.])
    print('TEMPORAL202B_TESTS_PASS',flush=True)
if __name__=='__main__':test()
