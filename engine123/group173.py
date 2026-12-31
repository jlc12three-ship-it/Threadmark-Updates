"""Coverage-expanding joint recovery with non-output background grouping.
All target rows remain real diarized speaker identities. Multiple less
relevant simultaneous speakers may share one model-conditioning row; its
output never enters the transcript. Same source clock and speaker-second
budget accounting. Research only, no user/reference labels in planning.
"""
from pathlib import Path
import sys,os,time,json,tempfile,wave
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/p) for p in ('engine123','engine122','engine121','engine120','engine119','engine118','engine114','prior/speech')]+[str(APP/'engine'),str(APP)]
import numpy as np
import packed_target_plan as packing
from posterior158 import checked
from lattice import key,mid
SR=packing.SR;HOP=packing.HOP;RAW=160;BACKGROUND=63
def plan_grouped(audio,turns,words,raw,budget=.25,grouped=True,selected_only=False):
    assert not (grouped and selected_only)
    assert 0<=budget<=.50
    duration=len(audio);p=checked(raw,duration,turns);labels=sorted({int(q['speaker']) for q in turns});frame=packing.FRAME;n=(duration+frame-1)//frame
    assert BACKGROUND not in labels
    if len(labels)<2:return [],dict(windows=0,speakerSeconds=0.,sourceSeconds=0.,proposals=0,groupedWindows=0)
    binary=packing.raster(turns,duration,labels);activity=binary.sum(axis=0)
    pp=np.pad(p,((0,max(0,2*n-len(p))),(0,0)))[:2*n].reshape(n,2,p.shape[1]).mean(axis=1)
    observed=np.zeros_like(binary);anchored=np.zeros_like(binary)
    for w in words:
        who=w.get('speaker')
        if who not in labels or not key(w):continue
        i=labels.index(who);a=max(0,int((w['start']-.055)*SR/frame));b=min(n,int(np.ceil((w['end']+.055)*SR/frame)))
        observed[i,a:b]=True
        a=max(0,int((w['start']-.32)*SR/frame));b=min(n,int(np.ceil((w['end']+.32)*SR/frame)));anchored[i,a:b]=True
    risk=np.zeros_like(binary,dtype=float);cores={}
    for i,who in enumerate(labels):
        co=binary[i]&(activity>=2);opp=np.max(np.delete(pp,who,axis=1),axis=1);active=pp[:,who];other=np.any(np.delete(anchored,i,axis=0),axis=0)
        risk[i]=co*(~observed[i])*(.35+.65*active)*(.60+.40*opp)*(.55+.45*other)
        spans=[]
        for a,b in packing.join(packing.intervals(co),gap=4):
            for l in range(a,b,90):
                r=min(b,l+90)
                if np.count_nonzero(risk[i,l:r]>.15)>=3:spans.append((l,r))
        cores[who]=spans
    spans=sorted({(max(0,a*frame-int(.60*SR))//HOP*HOP,min(duration,packing.pad(b*frame+int(.60*SR)))) for v in cores.values() for a,b in v})
    candidates=[]
    for l,r in spans:
        if r-l<.32*SR:continue
        ids=sorted(w for w in labels if any(q['speaker']==w and min(r/SR,q['end'])-max(l/SR,q['start'])>=.08 for q in turns))
        if not 2<=len(ids)<=8:continue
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
        cost=(r-l)*(len({s for _,_,s in rr}) if selected_only else len(rows));candidates.append((mass/(cost/frame+10.),l,r,rows,groups,rr,cost))
    chosen=[];spent=0;grouped_count=0;original_speaker_samples=0
    for _,l,r,ids,groups,rr,cost in sorted(candidates,key=lambda x:(-x[0],x[1],x[2])):
        if spent+cost>duration*budget or len(chosen)>=32 or any(min(r,q['r'])>max(l,q['l']) for q in chosen):continue
        edges=np.r_[np.arange(l,r,HOP),r];z=np.clip(edges/RAW,0,len(p));ix=np.minimum(z.astype(int),len(p)-1)
        cols=np.stack([np.max(p[:,g],axis=1) for g in groups],axis=1);cs=np.vstack([np.zeros((1,len(ids))),np.cumsum(cols,axis=0,dtype=np.float64)])
        integral=cs[ix]+(z-ix)[:,None]*cols[ix];rows=np.clip(np.diff(integral,axis=0)/np.maximum(1e-8,np.diff(edges)[:,None]/RAW),0.,1.).T.tolist()
        assert all(len(row)==(r-l+HOP-1)//HOP for row in rows)
        assert BACKGROUND not in [s for _,_,s in rr]
        chosen.append(dict(l=l,r=r,labels=ids,cores=rr,rows=rows));
        if grouped or selected_only:chosen[-1]["priority"]=len(chosen)-1
        spent+=cost;grouped_count+=int(BACKGROUND in ids);original_speaker_samples+=(r-l)*sum(map(len,groups))
    chosen.sort(key=lambda q:q['l'])
    return chosen,dict(windows=len(chosen),speakerSeconds=spent/SR,sourceSeconds=sum(q['r']-q['l'] for q in chosen)/SR,proposals=len(candidates),groupedWindows=grouped_count,ungroupedEquivalentSeconds=original_speaker_samples/SR)
def budget(length,elapsed):
    # 16.9 conservative estimate; larger cap is only used when measured
    # primary pass genuinely leaves additional compute time.
    headroom=length/5.25-elapsed
    cap=min(.50,max(0.,(headroom-1.5)/(.32*length)))
    return cap if cap*length>=3. else 0.
def test():
    from residual164 import plan_residual
    audio=np.zeros(120*SR,np.float32);p=np.full((12000,4),.8)
    turns=[dict(start=0.,end=20.,speaker=0),dict(start=1.,end=3.,speaker=1),dict(start=1.,end=3.,speaker=2),dict(start=1.,end=3.,speaker=3)]
    def w(a,b,who):return dict(text='yes',start=a,end=b,speaker=who)
    words=[w(1,3,0),w(1,3,1),w(1,3,2)]
    raw=dict(rawActivity10ms=p.tolist());original,_=plan_residual(audio,turns,words,raw,.25);new,s=plan_grouped(audio,turns,words,raw,.25,False)
    assert new==original
    g,t=plan_grouped(audio,turns,words,raw,.25,True)
    assert g and g[0]['labels']==[3,BACKGROUND] and t['groupedWindows']>=1
    assert t['speakerSeconds']<t['ungroupedEquivalentSeconds'] and all(x[2]!=BACKGROUND for q in g for x in q['cores'])
    z,v=plan_grouped(audio,turns,words,raw,.25,False,True)
    assert len(z[0]["labels"])==4 and {s for _,_,s in z[0]["cores"]}=={3}
    assert v["speakerSeconds"]<v["ungroupedEquivalentSeconds"]
    assert budget(120,5.)>.25 and budget(120,24.)==0.
    print('GROUP171_TESTS_PASS',flush=True)
if __name__=='__main__':test()
