"""Probability-aware recovery budget and recording-disjoint speaker calibration.
No references in planning/decoding/inference. Training features arise from
unmodified native + local-merge acoustic observations before any learned
sequence model, preventing indirect same-recording exposure. Only aggregate
metrics are output; no training rows, words or activity arrays exported.
"""
from pathlib import Path
import os,sys,time,json,tempfile,wave,math
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd();sys.path[:0]=[str(ROOT/p) for p in ('engine123','engine122','engine121','engine120','engine119','engine118','engine114','prior/speech')]+[str(APP/'engine'),str(APP)]
import numpy as np
import packed_target_plan as packing
import adaptive_dilation148 as dil
from posterior158 import prepare as mask_prepare,checked
SR=packing.SR
from local_overlap_fusion import local_merge
from overlap_metrics124 import overlap_metrics
from learned_ranker132 import fit
import sequence147 as seq
import speaker139 as sp
def mdl(c):return tuple(np.asarray(c[k]) for k in ('mean','scale','coefficients'))
def augment(words,acts,p):
    n=len(p)
    def span(a,b):
        l=max(0,min(n-1,int(math.floor(a*100))));r=max(l+1,min(n,int(math.ceil(b*100))))
        return p[l:r]
    out=[]
    for a in acts:
        w=words[a['index']];who=a['who']
        assert 0<=who<p.shape[1]
        def v(a,b):
            q=span(a,b);return q[:,who],np.max(np.delete(q,who,axis=1),axis=1)
        t,o=v(w['start'],w['end']);near,others=v(w['start']-.15,w['end']+.15);left,_=v(w['start']-.25,w['start']);right,_=v(w['end'],w['end']+.25)
        # Pure activity features; speaker ID and token identity not features.
        x=[float(q) for q in (t.mean(),t.max(),t.min(),o.mean(),(t-o).mean(),(t*o).mean(),near.mean(),(near-others).mean(),((near>.50)&(others<.45)).mean(),left.mean(),right.mean())]
        out.append(dict(a,x=np.r_[a['x'],x]))
    return out
def test():
    p=np.tile(np.array([[.9,.2]]),(1000,1));words=[dict(start=1.,end=1.2,text='yes',speaker=0)]
    a=[dict(index=0,who=0,kind='identity',x=np.zeros(30)),dict(index=0,who=1,kind='identity',x=np.zeros(30))]
    g=augment(words,a,p);assert len(g[0]['x'])==41 and g[0]['x'][30]>.8 and g[1]['x'][30]<.3
    audio=np.ones(20*SR,dtype=np.float32)*.04
    turns=[dict(start=0.,end=7.,speaker=0),dict(start=7.,end=10.,speaker=1),dict(start=11.,end=18.,speaker=0),dict(start=12.,end=12.4,speaker=1)]
    base=[dict(start=7.2,end=7.5,text='hello',speaker=1),dict(start=12.,end=12.3,text='one',speaker=0)]
    plan,stats=packing.plan(audio,turns,base,.5,context='posterior-risk',posterior=np.full((2000,2),.8));assert plan['packs'] and stats['reservedSeconds']<=10
    print('POSTERIOR160_TESTS_PASS',flush=True)
def score(e,route,kind,out,seconds,detail):
    print('POSTERIOR160_RESULT',json.dumps(dict(case=e['case'],variant=route+'-'+kind,metrics=overlap_metrics(e['ref'],out,e['turns']),seconds=seconds,speed=e['duration']/seconds,details=detail)),flush=True)
def trial(name,fmt,audio,ref,cv,scv):
    from vox_trial import native_pipeline
    from rawpair124 import fused
    from risk_recheck144 import Worker
    duration=len(audio)/SR;entries=[]
    with tempfile.TemporaryDirectory() as d:
        folder=Path(d);tick=time.monotonic();prior=os.environ.get('TM_RAW_ACTIVITY');os.environ['TM_RAW_ACTIVITY']='1'
        try:raw,_,_=native_pipeline(fmt,audio,folder,.20)
        finally:
            if prior is None:os.environ.pop('TM_RAW_ACTIVITY',None)
            else:os.environ['TM_RAW_ACTIVITY']=prior
        turns=raw['diarization'];base=fused(raw['draft'],raw['conditioned'],turns);p=checked(raw,len(audio),turns);bt=time.monotonic()-tick
        e=dict(case=name,ref=ref,turns=turns,duration=duration,baseSeconds=bt)
        score(e,'native','baseline',base,bt,{})
        native=dict(family='native',seconds=0.,words=raw['conditioned'],turns=turns,cores=[(0.,duration)])
        assert name not in cv['trainingCases'] and name not in scv['trainingCases']
        with Worker(fmt,folder,'packed_worker158') as worker:
            for route in ('local','posterior-risk'):
                tick=time.monotonic();plan,ps=packing.plan(audio,turns,base,.36,context=route,posterior=p if route!='local' else None);wav,v,maps,vs=dil.virtual(audio,plan);cores=[(a/SR,b/SR) for q in maps for a,b in q['cores']]
                st=mask_prepare(raw,len(audio),turns,v,maps);pt=time.monotonic()-tick
                tick=time.monotonic();read=worker.read(wav,v,mode='posterior');wd,rejected=dil.restore(read['words'],maps);out,_,fs=local_merge(base,wd,turns,cores,False);extra=pt+worker.boot+time.monotonic()-tick
                views={'native':native,'packed':dict(family='packed',seconds=extra,words=wd,turns=turns,cores=cores)}
                # Supervised calibration training uses ONLY pre-sequence
                # acoustic words, not any existing model's predictions.
                train=augment(out,sp.candidates(out,turns,views),p)
                labels=sp.training_labels(ref,out,turns,train)
                tick=time.monotonic();a=seq.candidate_actions(out,turns,views);o,ss=seq.apply(out,turns,a,seq.probabilities(mdl(scv),a),.30,.70);seqtime=time.monotonic()-tick
                tick=time.monotonic();ac=sp.candidates(o,turns,views);acttime=time.monotonic()-tick
                tick=time.monotonic();frozen,spstats=sp.apply(o,ac,mdl(cv),.57,.46,.10);frozen_time=time.monotonic()-tick
                tick=time.monotonic();ext=augment(o,ac,p);augtime=time.monotonic()-tick
                detail=dict(plan=ps,virtual=vs,mask=st,decodedSeconds=read['decodedSeconds'],fusion=fs,sequence=ss)
                entries.append(dict(e=e,route=route,base=o,frozen=frozen,baseCost=bt+extra+seqtime+acttime,frozenTime=frozen_time,augTime=augtime,acts=ext,train=train,labels=labels,detail=detail,spstats=spstats))
        for row in entries:
            row['baseCost']+=worker.closeSeconds
            score(e,row['route'],'frozen',row['frozen'],row['baseCost']+row['frozenTime'],dict(row['detail'],speaker=row['spstats']))
    return entries
def main():
    test()
    if '--test' in sys.argv:return
    from fixtures import DIR
    from meeting_fixed import prepare
    import maptask
    cv=json.loads((ROOT/'engine123/speaker143-cv.json').read_text());scv=json.loads((ROOT/'engine123/sequence147-cv.json').read_text());fmt=os.environ['TM_INT_FORMAT'];failed=0;entries=[]
    cases=[('AMI-'+n,lambda n=n,s=s:prepare(n,DIR,s,120)) for n,s in (('ES2004a',780),('ES2011a',730),('ES2009a',1130))]+[('MapTask-'+c[0],lambda c=c:maptask.prepare(c,DIR,APP/'models'/'fixture-lab')) for c in maptask.DEV]
    for name,prep in cases:
        try:
            ref=prep()
            with wave.open(str(DIR/'meeting.wav'),'rb') as f:
                assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,SR,2);audio=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(np.float32)/32768
            entries.extend(trial(name,fmt,audio,ref,cv[name],scv[name]))
        except Exception as e:
            failed+=1;print('POSTERIOR160_FAILURE',name,type(e).__name__,str(e)[:250],flush=True);import traceback;traceback.print_exc()
    if failed or len(entries)!=12:raise SystemExit('incomplete actual development benchmark')
    models={}
    for row in entries:
        e=row['e'];c=e['case']
        if c not in models:
            training=[(q['e']['case'],q['train'],q['labels']) for q in entries if q['e']['case']!=c]
            assert len({k for k,_,_ in training})==5
            m,_,s=fit(training);models[c]=(m,s)
        m,s=models[c];tick=time.monotonic();out,stats=sp.apply(row['base'],row['acts'],m,.57,.46,.10);applytime=time.monotonic()-tick
        score(e,row['route'],'disjoint-posterior',out,row['baseCost']+row['augTime']+applytime,dict(row['detail'],speaker=stats,training=s,featureSeconds=row['augTime']))
if __name__=='__main__':main()
