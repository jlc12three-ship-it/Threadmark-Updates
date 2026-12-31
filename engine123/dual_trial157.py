"""Actual native paired full and residual compact-context recovery.
All acoustic words from existing public benchmark audio. No evidence
payloads, raw transcript or user data are logged or stored by this trial.
"""
from pathlib import Path
import os,sys,time,json,tempfile,wave
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd();sys.path[:0]=[str(ROOT/p) for p in ('engine123','engine122','engine121','engine120','engine119','engine118','engine114','prior/speech')]+[str(APP/'engine'),str(APP)]
import numpy as np
import packed_target_plan as packing
import adaptive_dilation148 as dil
from vox_trial import native_pipeline,SR
from rawpair124 import fused
from local_overlap_fusion import local_merge,overlap
from lattice import key,mid
from overlap_metrics124 import overlap_metrics

from risk_recheck144 import Worker
import speaker139 as speaker
import sequence147 as seq

def disagreement(base,raw,turns):
    # Absence outside actually processed conditioned cores is NOT evidence.
    cores=raw['core'];draft=raw['draft'];cond=raw['conditioned']
    def has(w,arr,who=False):
        return any(abs(mid(p)-mid(w))<=.35 and key(p)==key(w) and (not who or p.get('speaker')==w.get('speaker')) for p in arr)
    return [w for w in base if w.get('speaker') is not None and key(w) and overlap(w,turns) and any(a<=mid(w)<b for a,b in cores) and (not has(w,draft) or not has(w,cond,True))]
def test():
    turns=[dict(start=0.,end=4.,speaker=0),dict(start=1.,end=2.,speaker=1)]
    b=[dict(text='hello',start=1.2,end=1.5,speaker=0),dict(text='yes',start=3.,end=3.2,speaker=0)]
    raw=dict(core=[(1.,2.)],draft=[b[0]],conditioned=[])
    assert disagreement(b,raw,turns)==[b[0]]
    raw['conditioned']=[b[0]];assert disagreement(b,raw,turns)==[]
    packing.test();print('CONTEXT155_TESTS_PASS',flush=True)
def model(cv):return (np.array(cv['mean']),np.array(cv['scale']),np.array(cv['coefficients']))
def trial(name,fmt,audio,ref,cv,scv):
    duration=len(audio)/SR;res=[]
    with tempfile.TemporaryDirectory() as d:
        folder=Path(d);t=time.monotonic();raw,_,_=native_pipeline(fmt,audio,folder,.20);turns=raw['diarization'];base=fused(raw['draft'],raw['conditioned'],turns);bt=time.monotonic()-t
        views={'native':dict(family='native',seconds=0.,words=raw['conditioned'],turns=turns,cores=[(0.,duration)])}
        res.append(('baseline',base,bt,{}))
        selection={}
        with Worker(fmt,folder) as worker:
            for mode in ('expanded','compact-risk','residual-compact'):
                tick=time.monotonic();plan_base=selection['expanded'][0] if mode=='residual-compact' else base;unc=disagreement(plan_base,raw,turns) if mode=='compact-risk' else [];p,ps=packing.plan(audio,turns,plan_base,.16 if mode=='residual-compact' else .40 if mode=='compact-risk' else .36,context='compact-risk' if mode!='expanded' else 'local',uncertainty=unc);wav,v,maps,vs=dil.virtual(audio,p);pt=time.monotonic()-tick;cores=[(a/SR,b/SR) for q in maps for a,b in q['cores']]
                tick=time.monotonic();read=worker.read(wav,v);wd,rejected=dil.restore(read['words'],maps);out,_,fs=local_merge(base,wd,turns,cores,False);extra=pt+worker.boot+time.monotonic()-tick
                detail=dict(plan=ps,virtual=vs,disagreementWords=len(unc),decodedSeconds=read['decodedSeconds'],fusion=fs,rejected=rejected)
                selection[mode]=(out,extra,detail);views[mode]=dict(family='packed',seconds=extra,words=wd,turns=turns,cores=cores);v2={'native':views['native'],mode:views[mode]}
            assert cv and name not in cv['trainingCases'] and name not in scv['trainingCases']
            initial,first,det=selection['expanded']
            for mode in ('single','compact-risk','residual-compact'):
                v2={k:views[k] for k in (('native','expanded') if mode=='single' else ('native','expanded',mode))}
                extra=first if mode=='single' else first+selection[mode][1]-worker.boot
                for merge in ((False,) if mode=='single' else (False,True)):
                    tick=time.monotonic();out=initial
                    if merge:out,_,fs=local_merge(out,views[mode]['words'],turns,views[mode]['cores'],False)
                    else:fs={}
                    a=seq.candidate_actions(out,turns,v2);o,st=seq.apply(out,turns,a,seq.probabilities(model(scv),a),.30,.70)
                    ac=speaker.candidates(o,turns,v2);o,ss=speaker.apply(o,ac,model(cv),.57,.46,.10)
                    detail=dict(first=det,secondary=selection[mode][2] if mode!='single' else None,sequence=st,speaker=ss,localMerge=fs,selectSeconds=time.monotonic()-tick)
                    res.append((mode+('-merge' if merge else '-sequence'),o,bt+extra+detail['selectSeconds'],detail))
        for mode,out,elapsed,details in res:
            if mode!='baseline':elapsed+=worker.closeSeconds
            print('DUAL157_ACTUAL',json.dumps(dict(case=name,variant=mode,metrics=overlap_metrics(ref,out,turns),seconds=elapsed,speed=duration/elapsed,details=details)),flush=True)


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
            failed+=1;print('DUAL157_FAILURE',name,type(e).__name__,str(e)[:500],flush=True);import traceback;traceback.print_exc()
    if failed:raise SystemExit(f'{failed} incomplete benchmark cases')
