"""Coverage-expanding joint recovery with non-output background grouping.
All target rows remain real diarized speaker identities. Multiple less
relevant simultaneous speakers may share one model-conditioning row; its
output never enters the transcript. Same source clock and speaker-second
budget accounting. Research only, no user/reference labels in planning.
"""
from pathlib import Path
import sys,os,time,json,tempfile,wave,bisect
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/p) for p in ('engine123','engine122','engine121','engine120','engine119','engine118','engine114','prior/speech')]+[str(APP/'engine'),str(APP)]
import numpy as np
import packed_target_plan as packing
from posterior158 import checked
from lattice import key,mid
SR=packing.SR;HOP=packing.HOP;RAW=160;BACKGROUND=63
def optimize(candidates,cap,max_windows=32):
    # Weighted nonoverlapping interval selection with a joint speaker-time
    # knapsack. Round cost UP to native frame units: exact cost never
    # exceeds the user-facing budget. Risk never comes from references.
    if not candidates or cap<HOP:return []
    items=sorted(candidates,key=lambda x:(x[2],x[1],-x[0]))
    n=len(items);B=int(cap//HOP);K=min(max_windows,n)
    ends=[q[2] for q in items];pred=[bisect.bisect_right(ends,q[1],0,i) for i,q in enumerate(items)]
    charge=[(q[6]+HOP-1)//HOP for q in items]
    # Store exact-count states. Capacity is "at most", so a lower-cost
    # solution is preferred on ties. Empty solution feasible at all caps.
    dp=np.full((n+1,K+1,B+1),-np.inf,dtype=np.float64);dp[0,0,:]=0.
    for i,q in enumerate(items,1):
        dp[i]=dp[i-1];c=charge[i-1]
        if c<=B:
            alt=dp[pred[i-1],:K,:B+1-c]+q[7]
            np.maximum(dp[i,1:,c:],alt,out=dp[i,1:,c:])
    k=int(np.argmax(dp[n,:,B]));best=dp[n,k,B];b=int(np.flatnonzero(dp[n,k,:]==best)[0])
    chosen=[];i=n
    while i and k:
        if dp[i,k,b]==dp[i-1,k,b]:i-=1;continue
        q=items[i-1];c=charge[i-1]
        assert b>=c and np.isfinite(dp[i,k,b])
        chosen.append(q);b-=c;k-=1;i=pred[i-1]
    assert k==0 and sum(q[6] for q in chosen)<=cap and len(chosen)<=max_windows
    # Priority order still highest residual density first, for a possible
    # runtime deadline. Intervals themselves were jointly optimized.
    return sorted(chosen,key=lambda q:(-q[0],q[1],q[2]))
def plan_grouped(audio,turns,words,raw,budget=.25,grouped=False,selection='greedy',views=None,pair_only=False,trim_pair_context=False,min_speakers=2,max_speakers=8,triple_only=False):
    assert selection in ('greedy','optimal','ambiguity-optimal')
    assert not grouped
    assert not triple_only or (min_speakers==3 and max_speakers==3)
    assert 2<=min_speakers<=max_speakers<=8
    assert 0<=budget<=.50
    duration=len(audio);p=checked(raw,duration,turns);labels=sorted({int(q['speaker']) for q in turns});frame=packing.FRAME;n=(duration+frame-1)//frame
    assert BACKGROUND not in labels
    if len(labels)<2:return [],dict(windows=0,speakerSeconds=0.,sourceSeconds=0.,proposals=0,groupedWindows=0)
    binary=packing.raster(turns,duration,labels);activity=binary.sum(axis=0)
    pp=np.pad(p,((0,max(0,2*n-len(p))),(0,0)))[:2*n].reshape(n,2,p.shape[1]).mean(axis=1)
    observed=np.zeros_like(binary);anchored=np.zeros_like(binary);trusted=np.zeros_like(binary)
    indices=[]
    if selection=='ambiguity-optimal':
        from collections import defaultdict
        for name in ('native','packed'):
            index=defaultdict(list)
            for q in (views or {}).get(name,{}).get('words',[]):
                if q.get('speaker') in labels and key(q):index[(q['speaker'],key(q))].append(mid(q))
            for v in index.values():v.sort()
            indices.append(index)
    def votes(w):
        k=(w['speaker'],key(w));t=mid(w)
        for index in indices:
            v=index.get(k,[]);i=bisect.bisect_left(v,t-.28)
            if i==len(v) or v[i]>t+.28:return False
        return bool(indices)
    for w in words:
        who=w.get('speaker')
        if who not in labels or not key(w):continue
        i=labels.index(who);a=max(0,int((w['start']-.055)*SR/frame));b=min(n,int(np.ceil((w['end']+.055)*SR/frame)))
        observed[i,a:b]=True
        if selection=='ambiguity-optimal':
            # Same native lexical observation in both existing actual
            # decoding views (not independent models). Weakly observed
            # words get lower priority than genuinely empty activity.
            if votes(w):trusted[i,a:b]=True
        a=max(0,int((w['start']-.32)*SR/frame));b=min(n,int(np.ceil((w['end']+.32)*SR/frame)));anchored[i,a:b]=True
    risk=np.zeros_like(binary,dtype=float);cores={}
    for i,who in enumerate(labels):
        co=binary[i]&(activity>=(3 if triple_only else 2));opp=np.max(np.delete(pp,who,axis=1),axis=1);active=pp[:,who];other=np.any(np.delete(anchored,i,axis=0),axis=0)
        need=(~observed[i]).astype(float)
        if selection=='ambiguity-optimal':need+=.38*(observed[i]&~trusted[i])
        risk[i]=co*need*(.35+.65*active)*(.60+.40*opp)*(.55+.45*other)
        spans=[]
        for a,b in packing.join(packing.intervals(co),gap=4):
            for l in range(a,b,90):
                r=min(b,l+90)
                if np.count_nonzero(risk[i,l:r]>.15)>=3:spans.append((l,r))
        cores[who]=spans
    spans=sorted({(max(0,a*frame-int(.60*SR))//HOP*HOP,min(duration,packing.pad(b*frame+int(.60*SR)))) for v in cores.values() for a,b in v})
    original_spans=len(spans)
    if trim_pair_context and pair_only:
        from itertools import combinations
        extras=set(spans)
        for i,j in combinations(range(len(labels)),2):
            others=[k for k in range(len(labels)) if k not in (i,j)]
            free=~np.any(binary[others],axis=0) if others else np.ones(n,bool)
            pair_activity=binary[i]&binary[j]
            for a,b in packing.intervals(free):
                lo=(a*frame+HOP-1)//HOP*HOP;hi=min(duration,b*frame//HOP*HOP)
                if b==n:hi=duration
                if hi-lo<.32*SR:continue
                for l,r in spans:
                    x=max(l,lo);y=min(r,hi)
                    if y-x>=.32*SR and np.count_nonzero(pair_activity[x//frame:min(n,(y+frame-1)//frame)])>=3:extras.add((x,y))
        spans=sorted(extras)
    candidates=[]
    for l,r in spans:
        if r-l<.32*SR:continue
        ids=sorted(w for w in labels if any(q['speaker']==w and min(r/SR,q['end'])-max(l/SR,q['start'])>=.08 for q in turns))
        if not min_speakers<=len(ids)<=max_speakers or (pair_only and len(ids)!=2):continue
        rr=[(max(l,x*frame),min(r,y*frame),who) for who in ids for x,y in cores[who] if min(r,y*frame)>max(l,x*frame)]
        if not rr:continue
        masses={who:sum(float(risk[labels.index(who),x//frame:min(n,(y+frame-1)//frame)].sum()) for x,y,s in rr if s==who) for who in ids}
        groups=[[who] for who in ids];rows=ids
        if grouped and len(ids)>=3:
            peak=max(masses.values())
            # Focus actual target rows on the meaningful residual voices.
            # If one or more unselected voices remain, represent their
            # actual combined activity as non-output background, never a
            # new speaker. No reduction for genuine two-speaker mixtures.
            targets=[who for who in ids if masses[who]>=.45*peak and masses[who]>0.]
            rest=[who for who in ids if who not in targets]
            if targets and len(rest)>=2:
                rows=targets+[BACKGROUND];groups=[[who] for who in targets]+[rest]
                rr=[(x,y,s) for x,y,s in rr if s in targets]
        mass=sum(masses[who] for who in rows if who!=BACKGROUND)
        cost=(r-l)*len(rows);candidates.append((mass/(cost/frame+10.),l,r,rows,groups,rr,cost,mass))
    chosen=[];spent=0;grouped_count=0;original_speaker_samples=0;selectedRisk=0.
    ordered=sorted(candidates,key=lambda x:(-x[0],x[1],x[2])) if selection=='greedy' else optimize(candidates,duration*budget)
    for _,l,r,ids,groups,rr,cost,mass in ordered:
        if spent+cost>duration*budget or len(chosen)>=32 or any(min(r,q['r'])>max(l,q['l']) for q in chosen):continue
        edges=np.r_[np.arange(l,r,HOP),r];z=np.clip(edges/RAW,0,len(p));ix=np.minimum(z.astype(int),len(p)-1)
        cols=np.stack([np.max(p[:,g],axis=1) for g in groups],axis=1);cs=np.vstack([np.zeros((1,len(ids))),np.cumsum(cols,axis=0,dtype=np.float64)])
        integral=cs[ix]+(z-ix)[:,None]*cols[ix];rows=np.clip(np.diff(integral,axis=0)/np.maximum(1e-8,np.diff(edges)[:,None]/RAW),0.,1.).T.tolist()
        assert all(len(row)==(r-l+HOP-1)//HOP for row in rows)
        assert BACKGROUND not in [s for _,_,s in rr]
        chosen.append(dict(l=l,r=r,labels=ids,cores=rr,rows=rows));
        if selection!="greedy":chosen[-1]["priority"]=len(chosen)-1
        selectedRisk+=mass
        spent+=cost;grouped_count+=int(BACKGROUND in ids);original_speaker_samples+=(r-l)*sum(map(len,groups))
    chosen.sort(key=lambda q:q['l'])
    return chosen,dict(windows=len(chosen),speakerSeconds=spent/SR,sourceSeconds=sum(q['r']-q['l'] for q in chosen)/SR,proposals=len(candidates),groupedWindows=grouped_count,ungroupedEquivalentSeconds=original_speaker_samples/SR,selectedRisk=selectedRisk,trimmedProposals=len(spans)-original_spans)
def budget(length,elapsed):
    # 16.9 conservative estimate; larger cap is only used when measured
    # primary pass genuinely leaves additional compute time.
    headroom=length/5.25-elapsed
    cap=min(.50,max(0.,(headroom-1.5)/(.32*length)))
    return cap if cap*length>=3. else 0.
def test():
    from residual164 import plan_residual
    from itertools import combinations
    rng=np.random.default_rng(175)
    for trial in range(100):
        n=8;cap=int(rng.integers(3,14))*HOP;items=[]
        for i in range(n):
            l=int(rng.integers(0,12))*HOP;r=l+int(rng.integers(1,5))*HOP;cost=(r-l)*int(rng.integers(1,4));mass=float(rng.integers(1,16))
            items.append((mass/(cost/HOP+1),l,r,[],[],[],cost,mass))
        result=optimize(items,cap,4);got=sum(q[7] for q in result)
        best=0.
        for k in range(5):
            for combo in combinations(items,k):
                q=sorted(combo,key=lambda x:x[1])
                if sum(x[6] for x in q)<=cap and all(x[2]<=y[1] for x,y in zip(q,q[1:])):best=max(best,sum(x[7] for x in q))
        assert got==best,(got,best)
    audio=np.zeros(120*SR,np.float32);p=np.full((12000,2),.8)
    turns=[dict(start=0.,end=20.,speaker=0),dict(start=1.,end=3.,speaker=1),dict(start=10.,end=12.,speaker=1)]
    def w(a,b,who):return dict(text='yes',start=a,end=b,speaker=who)
    words=[w(1,3,0),w(1,3,1),w(10,12,0)]
    raw=dict(rawActivity10ms=p.tolist());g,gs=plan_grouped(audio,turns,words,raw,.25)
    old,_=plan_residual(audio,turns,words,raw,.25);assert g==old
    o,os=plan_grouped(audio,turns,words,raw,.25,selection='optimal')
    assert os['selectedRisk']>=gs['selectedRisk']-1e-8
    a,ss=plan_grouped(audio,turns,words,raw,.25,selection='ambiguity-optimal',views={})
    assert ss['proposals']>gs['proposals']
    assert all(x['r']<=y['l'] for x,y in zip(a,a[1:]))
    p=np.full((12000,3),.8);raw=dict(rawActivity10ms=p.tolist())
    turns=[dict(start=0.,end=5.,speaker=0),dict(start=.8,end=2.,speaker=1),dict(start=1.5,end=4.1,speaker=2)]
    tri,st=plan_grouped(audio,turns,[],raw,.24,False,selection='optimal',min_speakers=3,max_speakers=3,triple_only=True)
    assert tri and all(len(q['labels'])==3 for q in tri)
    assert all(a>=1.5*SR and b<=2.*SR+packing.FRAME for q in tri for a,b,_ in q['cores'])
    print('TRIPLE_PLAN216_TESTS_PASS',flush=True)
if __name__=='__main__':test()

