"""Clock-indexed weighted monotone anchors; exact drop-in for sequence147.
Fenwick maximum prefix replaces the quadratic dynamic program. Equal
scores select the earliest predecessor, matching the reference algorithm.
No acoustic data, label, clock, or scoring change.
"""
from bisect import bisect_left,bisect_right
from collections import defaultdict
from pathlib import Path
import math,random,sys,time
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/p) for p in ('engine123','engine122','engine121','engine120')]
from lattice import key,mid
from sequence147 import anchors as reference

def anchors(base,read,who):
    b=[(i,w) for i,w in enumerate(base) if w.get('speaker')==who and key(w)]
    r=[(i,w) for i,w in enumerate(read) if w.get('speaker')==who and key(w)]
    b.sort(key=lambda x:mid(x[1]));r.sort(key=lambda x:mid(x[1]))
    by=defaultdict(list)
    for i,(k,w) in enumerate(b):by[key(w)].append((mid(w),i,k))
    nodes=[]
    for j,(k,w) in enumerate(r):
        x=mid(w);a=by[key(w)]
        # Extra one ULP beyond the clock bound; exact subtraction still
        # decides eligibility, including floating point boundary ties.
        l=bisect_left(a,(math.nextafter(x-.40,-math.inf),-1,-1));h=bisect_right(a,(math.nextafter(x+.40,math.inf),math.inf,math.inf))
        for t,i,l0 in a[l:h]:
            d=abs(x-t)
            if d<=.40:nodes.append((j,i,k,l0,1.-d))
    nodes.sort()
    score=[];prev=[];tree=[-1]*(len(b)+1)
    def better(a,b):
        if a<0:return b
        if b<0:return a
        return a if score[a]>score[b] or (score[a]==score[b] and a<b) else b
    def query(i):
        result=-1
        while i:
            result=better(result,tree[i]);i-=i&-i
        return result
    def update(i,value):
        i+=1
        while i<len(tree):
            tree[i]=better(tree[i],value);i+=i&-i
    start=0;best=-1
    while start<len(nodes):
        end=start+1
        while end<len(nodes) and nodes[end][0]==nodes[start][0]:end+=1
        # Strict read-index monotonicity: no predecessor may be a candidate
        # for this same read word. Publish the group only after all scores.
        for n in range(start,end):
            j,i,k,l,weight=nodes[n];prior=query(i)
            score.append(weight+(score[prior] if prior>=0 else 0.));prev.append(prior);best=better(best,n)
        for n in range(start,end):update(nodes[n][1],n)
        start=end
    out={}
    while best>=0:
        j,i,k,l,_=nodes[best];out[k]=l;best=prev[best]
    return out

def test():
    rng=random.Random(165)
    def fixture(n,offset=0.,rate=.3):
        return [dict(speaker=rng.randrange(3),text=str(rng.randrange(8)),start=i*rate+offset+rng.uniform(-.3,.3),end=i*rate+offset+.2+rng.uniform(-.05,.05)) for i in range(n)]
    for n in (0,1,2,8,50,200):
        for _ in range(25):
            b,r=fixture(n),fixture(n)
            for who in range(3):assert anchors(b,r,who)==reference(b,r,who)
    # Exact ambiguous clock ties and competing repeated tokens.
    b=[dict(speaker=0,text='yes',start=x,end=x) for x in (0.,0.,.4,.8)]
    r=[dict(speaker=0,text='yes',start=x,end=x) for x in (.4,.4,.8)]
    assert anchors(b,r,0)==reference(b,r,0)
    print('ANCHORS165_SYNTHETIC_TEST_PASS',flush=True)
def replay():
    from evidence124 import load_logs
    import sequence147 as seq
    from local_overlap_fusion import local_merge
    folder=ROOT/'engine123/evidence';paths=sorted(folder.glob('branch156-*.log'))+sorted(folder.glob('context155-*.log'))+sorted(folder.glob('adaptive148-*.log'))
    count=0;old=new=0.;actions=0
    for file in paths:
        for e in load_logs([file]).values():
            for name,v in e['views'].items():
                if name=='native' or v.get('failed'):continue
                base=local_merge(e['base'],v['words'],v['turns'],v['cores'],False)[0];views={'native':e['views']['native'],name:v}
                tick=time.perf_counter();a=seq.candidate_actions(base,e['turns'],views);old+=time.perf_counter()-tick
                try:
                    seq.anchors=anchors;tick=time.perf_counter();b=seq.candidate_actions(base,e['turns'],views);new+=time.perf_counter()-tick
                finally:seq.anchors=reference
                import numpy as np
                assert len(a)==len(b) and all({k:v for k,v in q.items() if k!='x'}=={k:v for k,v in p.items() if k!='x'} and np.array_equal(q['x'],p['x']) for q,p in zip(a,b))
                count+=1;actions+=len(a)
    print('ANCHORS165_ACTUAL_REPLAY_PASS',dict(views=count,actions=actions,referenceSeconds=round(old,3),optimizedSeconds=round(new,3),speedup=round(old/max(1e-9,new),2)),flush=True)
    # Long synthetic sequence, not ASR speed or natural corpus accuracy.
    b=[dict(speaker=0,text=str(i%17),start=i*.30,end=i*.30+.15) for i in range(24000)]
    r=[dict(w,start=w['start']+.05,end=w['end']+.05) for w in b]
    tick=time.perf_counter();x=reference(b[:2000],r[:2000],0);old=time.perf_counter()-tick
    tick=time.perf_counter();y=anchors(b[:2000],r[:2000],0);new=time.perf_counter()-tick
    assert x==y
    tick=time.perf_counter();full=anchors(b,r,0);elapsed=time.perf_counter()-tick
    assert len(full)==24000
    print('ANCHORS165_LONG_SYNTHETIC',dict(shortWords=2000,referenceSeconds=round(old,3),optimizedSeconds=round(new,3),speedup=round(old/new,2),longWords=24000,longSeconds=round(elapsed,3)),flush=True)
if __name__=='__main__':
    test()
    if '--test' not in sys.argv:replay()
