"""Pass calibrated genuine 10ms Sortformer posteriors into the existing
80ms target-conditioned decoder with exact original/warped sample clocks.
Only scalar aggregate metrics are exported. No other model or reference
enters the planner, and the binary-mask production candidate is unchanged.
"""
from pathlib import Path
import os,sys,time,json,tempfile,wave
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd();sys.path[:0]=[str(ROOT/p) for p in ('engine123','engine122','engine121','engine120','engine119','engine118','engine114','prior/speech')]+[str(APP/'engine'),str(APP)]
import numpy as np
import packed_target_plan as packing
import adaptive_dilation148 as dil
SR=packing.SR
from local_overlap_fusion import local_merge
from overlap_metrics124 import overlap_metrics
import sequence147 as seq
import speaker139 as sp
RAW_FRAME=160
def checked(raw,length,turns):
    p=np.asarray(raw['rawActivity10ms'],dtype=np.float64)
    assert p.ndim==2 and p.shape[0]>0 and p.shape[1]>=2 and p.shape[1]<=64
    assert np.isfinite(p).all() and (p>=-1e-6).all() and (p<=1+1e-6).all()
    # Exact crate predicts 10ms frames after 8x upsampling. Do not
    # silently rescale to make an incompatible model appear valid.
    assert abs(len(p)*RAW_FRAME-length)<=int(.5*SR),(p.shape,length)
    assert all(0<=q['speaker']<p.shape[1] for q in turns)
    return np.clip(p,0.,1.)
def prepare(raw,length,turns,plan,maps):
    p=checked(raw,length,turns);stats=dict(rawFrames=len(p),rows=0,coactiveRows=0,changedMass=0.)
    source={(q['speaker'],tuple(q['virtual'])):q for q in maps}
    for pack in plan['packs']:
        who=pack['speaker'];other=np.max(np.delete(p,who,axis=1),axis=1)
        pair=np.stack([p[:,who],other],axis=1);cs=np.vstack([np.zeros(2),np.cumsum(pair,axis=0)])
        def integral(x):
            z=np.clip(x/RAW_FRAME,0.,len(pair));lo=min(int(z),len(pair)-1);return cs[lo]+(z-lo)*pair[lo]
        for piece in pack['pieces']:
            l,r=piece['window'];q=source[(who,(l,r))];mask=[]
            for v in range(l,r,packing.HOP):
                a=dil.reverse(v-l,q['edges']);b=dil.reverse(min(r,v+packing.HOP)-l,q['edges'])
                # Area-average actual evidence in original source clock.
                row=np.clip((integral(b)-integral(a))/max(1e-8,(b-a)/RAW_FRAME),0.,1.)
                mask.append(row.tolist());stats['rows']+=1;stats['coactiveRows']+=int(min(row)>=.35)
                stats['changedMass']+=float(abs(row[0]-round(row[0]))+abs(row[1]-round(row[1])))
            assert len(mask)==(r-l+packing.HOP-1)//packing.HOP
            piece['posteriorMasks']=mask
    return stats
def test():
    p=np.zeros((100,2));p[:50,0]=.9;p[25:75,1]=.7
    # A 160ms virtual window maps to 80ms original input.
    plan=dict(packs=[dict(speaker=0,pieces=[dict(window=[0,2560],cores=[[0,2560]])])])
    maps=[dict(speaker=0,virtual=[0,2560],edges=[[3200,4480,0,2560]])]
    st=prepare(dict(rawActivity10ms=p.tolist()),16000,[dict(speaker=0)],plan,maps)
    rows=plan['packs'][0]['pieces'][0]['posteriorMasks'];assert st['rows']==2
    assert abs(rows[0][0]-.9)<1e-8 and abs(rows[0][1])<1e-8
    assert abs(rows[1][0]-.9)<1e-8 and abs(rows[1][1]-.525)<1e-8
    try:checked(dict(rawActivity10ms=[[0.,1.]]),16000,[dict(speaker=0)])
    except AssertionError:pass
    else:raise AssertionError('invalid raw clock accepted')
    print('POSTERIOR158_TESTS_PASS',flush=True)
def mdl(c):return tuple(np.asarray(c[k]) for k in ('mean','scale','coefficients'))
def trial(name,fmt,audio,ref,cv,scv):
    from vox_trial import native_pipeline
    from rawpair124 import fused
    from risk_recheck144 import Worker
    duration=len(audio)/SR;res=[]
    with tempfile.TemporaryDirectory() as d:
        folder=Path(d);tick=time.monotonic()
        prior=os.environ.get('TM_RAW_ACTIVITY');os.environ['TM_RAW_ACTIVITY']='1'
        try:raw,_,_=native_pipeline(fmt,audio,folder,.20)
        finally:
            if prior is None:os.environ.pop('TM_RAW_ACTIVITY',None)
            else:os.environ['TM_RAW_ACTIVITY']=prior
        turns=raw['diarization'];base=fused(raw['draft'],raw['conditioned'],turns);bt=time.monotonic()-tick
        res.append(('baseline',base,bt,{}))
        tick=time.monotonic();p,ps=packing.plan(audio,turns,base,.36);wav,v,maps,vs=dil.virtual(audio,p);pt=time.monotonic()-tick;cores=[(a/SR,b/SR) for q in maps for a,b in q['cores']]
        tick=time.monotonic();st=prepare(raw,len(audio),turns,v,maps);mask_time=time.monotonic()-tick
        native=dict(family='native',seconds=0.,words=raw['conditioned'],turns=turns,cores=[(0.,duration)])
        with Worker(fmt,folder,'packed_worker158') as worker:
            for mode in ('soft-primed','posterior','posterior-contrast'):
                tick=time.monotonic();read=worker.read(wav,v,mode=mode);wd,rejected=dil.restore(read['words'],maps);out,_,fs=local_merge(base,wd,turns,cores,False);extra=pt+worker.boot+time.monotonic()-tick+(mask_time if mode!='soft-primed' else 0.)
                views={'native':native,'packed':dict(family='packed',seconds=extra,words=wd,turns=turns,cores=cores)}
                det=dict(plan=ps,virtual=vs,mask=st,maskSeconds=mask_time,decodedSeconds=read['decodedSeconds'],fusion=fs,rejected=rejected)
                assert name not in cv['trainingCases'] and name not in scv['trainingCases']
                tick=time.monotonic();a=seq.candidate_actions(out,turns,views);o,ss=seq.apply(out,turns,a,seq.probabilities(mdl(scv),a),.30,.70);ac=sp.candidates(o,turns,views);o,spstats=sp.apply(o,ac,mdl(cv),.57,.46,.10);res.append((mode,o,bt+extra+time.monotonic()-tick,dict(det,sequence=ss,speaker=spstats)))
        for mode,out,elapsed,details in res:
            if mode!='baseline':elapsed+=worker.closeSeconds
            print('POSTERIOR158_RESULT',json.dumps(dict(case=name,variant=mode,metrics=overlap_metrics(ref,out,turns),seconds=elapsed,speed=duration/elapsed,details=details)),flush=True)
if __name__=='__main__':
    test()
    if '--test' in sys.argv:raise SystemExit(0)
    from fixtures import DIR
    from meeting_fixed import prepare as meeting_prepare
    import maptask
    cv=json.loads((ROOT/'engine123/speaker143-cv.json').read_text());scv=json.loads((ROOT/'engine123/sequence147-cv.json').read_text());fmt=os.environ['TM_INT_FORMAT'];failed=0
    cases=[('AMI-'+n,lambda n=n,s=s:meeting_prepare(n,DIR,s,120)) for n,s in (('ES2004a',780),('ES2011a',730),('ES2009a',1130))]+[('MapTask-'+c[0],lambda c=c:maptask.prepare(c,DIR,APP/'models'/'fixture-lab')) for c in maptask.DEV]
    for name,prep in cases:
        try:
            ref=prep()
            with wave.open(str(DIR/'meeting.wav'),'rb') as f:
                assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,SR,2);audio=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(np.float32)/32768
            trial(name,fmt,audio,ref,cv[name],scv[name])
        except Exception as e:
            failed+=1;print('POSTERIOR158_FAILURE',name,type(e).__name__,str(e)[:400],flush=True);import traceback;traceback.print_exc()
    if failed:raise SystemExit(f'{failed} incomplete benchmark cases')
