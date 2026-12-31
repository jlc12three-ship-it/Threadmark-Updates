"""Joint-speaker residual verifier: allocate compute AFTER the primary pass.
Score actual unexplained target activity, not original first-read priorities.
The user/reference never enters planning. Joint CTC lexical conservation
and exact native timestamps are retained from the tested 15.9 adapter.
"""
from pathlib import Path
import os,sys,time,json,tempfile,wave
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/p) for p in ('engine123','engine122','engine121','engine120','engine119','engine118','engine114','prior/speech')]+[str(APP/'engine'),str(APP)]
import numpy as np
import packed_target_plan as packing
import adaptive_dilation148 as dil
from posterior158 import checked
from posterior_mask_fast162 import prepare as mask_prepare
from lattice import key,mid
from local_overlap_fusion import local_merge
from overlap_metrics124 import overlap_metrics
from pand159 import read_joint,mdl
import sequence147 as seq
import speaker139 as sp
SR=packing.SR;HOP=packing.HOP;RAW=160
def plan_residual(audio,turns,words,raw,budget=.25):
    assert 0<=budget<=.25
    duration=len(audio);p=checked(raw,duration,turns)
    labels=sorted({int(q['speaker']) for q in turns});frame=packing.FRAME;n=(duration+frame-1)//frame
    if len(labels)<2:return [],dict(windows=0,speakerSeconds=0.,sourceSeconds=0.,proposals=0)
    binary=packing.raster(turns,duration,labels);activity=binary.sum(axis=0)
    pp=np.pad(p,((0,max(0,2*n-len(p))),(0,0)))[:2*n].reshape(n,2,p.shape[1]).mean(axis=1)
    # Real lexical occupancy, including recovered primary words. Exclusive
    # words estimate each actual speaker's cadence, not a reference label.
    observed=np.zeros_like(binary);anchored=np.zeros_like(binary)
    for w in words:
        who=w.get('speaker')
        if who not in labels or not key(w):continue
        i=labels.index(who);a=max(0,int((w['start']-.055)*SR/frame));b=min(n,int(np.ceil((w['end']+.055)*SR/frame)))
        observed[i,a:b]=True
        a=max(0,int((w['start']-.32)*SR/frame));b=min(n,int(np.ceil((w['end']+.32)*SR/frame)));anchored[i,a:b]=True
    risk=np.zeros_like(binary,dtype=float);cores={}
    for i,who in enumerate(labels):
        co=binary[i]&(activity>=2)
        # Distinct audible speaker context helps disambiguate silence or
        # missed activity, but do not require the target to already exist.
        opp=np.max(np.delete(pp,who,axis=1),axis=1)
        active=pp[:,who];other=np.any(np.delete(anchored,i,axis=0),axis=0)
        risk[i]=co*(~observed[i])*(.35+.65*active)*(.60+.40*opp)*(.55+.45*other)
        spans=[]
        for a,b in packing.join(packing.intervals(co),gap=4):
            for l in range(a,b,90):
                r=min(b,l+90)
                if np.count_nonzero(risk[i,l:r]>.15)>=3:
                    spans.append((l,r))
        cores[who]=spans
    # Candidate shared source intervals, retain true co-speech cores rather
    # than unpacking or retranscribing ordinary dialogue.
    spans=sorted({(max(0,a*frame-int(.60*SR))//HOP*HOP,min(duration,packing.pad(b*frame+int(.60*SR)))) for v in cores.values() for a,b in v})
    candidates=[]
    for l,r in spans:
        if r-l<.32*SR:continue
        ids=sorted(w for w in labels if any(q['speaker']==w and min(r/SR,q['end'])-max(l/SR,q['start'])>=.08 for q in turns))
        if not 2<=len(ids)<=8:continue
        a=l//frame;b=min(n,(r+frame-1)//frame)
        # Account for all residual coactive cores that this exact source
        # window can verify together, including targets not initially read.
        rr=[(max(l,x*frame),min(r,y*frame),who) for who in ids for x,y in cores[who] if min(r,y*frame)>max(l,x*frame)]
        if not rr:continue
        mass=sum(float(risk[labels.index(who),x//frame:min(n,(y+frame-1)//frame)].sum()) for x,y,who in rr)
        cost=(r-l)*len(ids);candidates.append((mass/(cost/frame+10.),l,r,ids,rr,cost))
    chosen=[];spent=0
    for _,l,r,ids,rr,cost in sorted(candidates,key=lambda x:(-x[0],x[1],x[2])):
        if spent+cost>duration*budget or len(chosen)>=32 or any(min(r,q['r'])>max(l,q['l']) for q in chosen):continue
        edges=np.r_[np.arange(l,r,HOP),r];z=np.clip(edges/RAW,0,len(p));ix=np.minimum(z.astype(int),len(p)-1)
        cols=p[:,ids];cs=np.vstack([np.zeros((1,len(ids))),np.cumsum(cols,axis=0,dtype=np.float64)])
        integral=cs[ix]+(z-ix)[:,None]*cols[ix]
        rows=np.clip(np.diff(integral,axis=0)/np.maximum(1e-8,np.diff(edges)[:,None]/RAW),0.,1.).T.tolist()
        assert all(len(row)==(r-l+HOP-1)//HOP for row in rows)
        chosen.append(dict(l=l,r=r,labels=ids,cores=rr,rows=rows));spent+=cost
    chosen.sort(key=lambda q:q['l'])
    return chosen,dict(windows=len(chosen),speakerSeconds=spent/SR,sourceSeconds=sum(q['r']-q['l'] for q in chosen)/SR,proposals=len(candidates))
def test():
    audio=np.zeros(120*SR,np.float32);p=np.full((12000,2),.8)
    turns=[dict(start=0.,end=20.,speaker=0),dict(start=1.,end=3.,speaker=1),dict(start=10.,end=12.,speaker=1)]
    def w(a,b,who):return dict(text='yes',start=a,end=b,speaker=who)
    # First overlap already accounted for; second is residual.
    words=[w(1,3,0),w(1,3,1),w(10,12,0)]
    raw=dict(rawActivity10ms=p.tolist());chosen,s=plan_residual(audio,turns,words,raw,.25)
    assert chosen and all(q['l']>=8*SR for q in chosen)
    assert s['speakerSeconds']<=30 and len(chosen)<=32
    assert all(abs(v-.8)<1e-6 for row in chosen[0]['rows'] for v in row)
    assert plan_residual(audio,turns,words,raw,0)[0]==[]
    print('RESIDUAL164_TESTS_PASS',flush=True)
def select(base,turns,views,cv,scv):
    a=seq.candidate_actions(base,turns,views);out,s=seq.apply(base,turns,a,seq.probabilities(mdl(scv),a),.30,.70)
    out,ss=sp.apply(out,sp.candidates(out,turns,views),mdl(cv),.57,.46,.10)
    return out,dict(sequence=s,speaker=ss)
def trial(name,fmt,audio,ref,cv,scv):
    from vox_trial import native_pipeline
    from rawpair124 import fused
    from risk_recheck144 import Worker
    duration=len(audio)/SR
    def score(variant,out,seconds,detail):
        print('RESIDUAL164_RESULT',json.dumps(dict(case=name,variant=variant,metrics=overlap_metrics(ref,out,turns),seconds=seconds,speed=duration/seconds,details=detail)),flush=True)
    with tempfile.TemporaryDirectory() as d:
        folder=Path(d);tick=time.monotonic();prior=os.environ.get('TM_RAW_ACTIVITY');os.environ['TM_RAW_ACTIVITY']='1'
        try:raw,_,_=native_pipeline(fmt,audio,folder,.20)
        finally:
            if prior is None:os.environ.pop('TM_RAW_ACTIVITY',None)
            else:os.environ['TM_RAW_ACTIVITY']=prior
        turns=raw['diarization'];base=fused(raw['draft'],raw['conditioned'],turns);bt=time.monotonic()-tick
        score('baseline',base,bt,{})
        tick=time.monotonic();p,ps=packing.plan(audio,turns,base,.36);wav,v,maps,vs=dil.virtual(audio,p);cores=[(a/SR,b/SR) for q in maps for a,b in q['cores']]
        ms=mask_prepare(raw,len(audio),turns,v,maps);pt=time.monotonic()-tick
        with Worker(fmt,folder,'packed_worker158') as worker:
            tick=time.monotonic();r=worker.read(wav,v,mode='posterior');wd,_=dil.restore(r['words'],maps);expanded,_,fs=local_merge(base,wd,turns,cores,False);extra=pt+worker.boot+time.monotonic()-tick
        extra+=worker.closeSeconds
        views={'native':dict(family='native',seconds=0.,words=raw['conditioned'],turns=turns,cores=[(0.,duration)]),'packed':dict(family='packed',seconds=extra,words=wd,turns=turns,cores=cores)}
        assert name not in cv['trainingCases'] and name not in scv['trainingCases']
        tick=time.monotonic();primary,stats=select(expanded,turns,views,cv,scv);primarycost=bt+extra+time.monotonic()-tick
        score('posterior-frozen',primary,primarycost,dict(stats,mask=ms))
        # Retain every primary word in selection, but never count an
        # already accepted observation twice if it overlaps a joint read.
        tick=time.monotonic();chosen,jstats=plan_residual(audio,turns,primary,raw)
        ja,jread=read_joint(folder,audio,chosen,turns);jcores=[(a/SR,b/SR) for q in chosen for a,b,_ in q['cores']]
        # Use joint-only lexical alternatives. Speaker corrections run over
        # the same evidence but are limited to true overlap by existing gate.
        merged,_,fs=local_merge(primary,ja,turns,jcores,False)
        jview={'joint':dict(family='packed',seconds=jread,words=ja,turns=turns,cores=jcores)}
        a=seq.candidate_actions(merged,turns,jview);out,s=seq.apply(merged,turns,a,seq.probabilities(mdl(scv),a),.30,.70)
        # Avoid a second unrestricted label pass: only consider words
        # with a fresh matching joint acoustic observation in its core.
        eligible={i for i,w in enumerate(out) if any(a<=mid(w)<b for a,b in jcores) and any(key(w)==key(q) and abs(mid(w)-mid(q))<=.40 for q in ja)}
        actions=[a for a in sp.candidates(out,turns,dict(views,**jview)) if a['index'] in eligible]
        out,ss=sp.apply(out,actions,mdl(cv),.57,.46,.10)
        elapsed=primarycost+time.monotonic()-tick
        score('posterior-targeted-joint',out,elapsed,dict(joint=jstats,jointReadSeconds=jread,jointCandidateWords=len(ja),fusion=fs,sequence=s,speaker=ss))
if __name__=='__main__':
    test()
    if '--test' in sys.argv:raise SystemExit(0)
    from fixtures import DIR
    from meeting_fixed import prepare
    import maptask
    cv=json.loads((ROOT/'engine123/speaker143-cv.json').read_text());scv=json.loads((ROOT/'engine123/sequence147-cv.json').read_text());fmt=os.environ['TM_INT_FORMAT'];failed=0
    cases=[('AMI-'+n,lambda n=n,s=s:prepare(n,DIR,s,120)) for n,s in (('ES2004a',780),('ES2011a',730),('ES2009a',1130))]+[('MapTask-'+c[0],lambda c=c:maptask.prepare(c,DIR,APP/'models'/'fixture-lab')) for c in maptask.DEV]
    for name,prep in cases:
        try:
            ref=prep()
            with wave.open(str(DIR/'meeting.wav'),'rb') as f:
                assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,SR,2);audio=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(np.float32)/32768
            trial(name,fmt,audio,ref,cv[name],scv[name])
        except Exception as e:
            failed+=1;print('RESIDUAL164_FAILURE',name,type(e).__name__,str(e)[:220],flush=True);import traceback;traceback.print_exc()
    if failed:raise SystemExit(f'{failed} incomplete benchmark cases')
