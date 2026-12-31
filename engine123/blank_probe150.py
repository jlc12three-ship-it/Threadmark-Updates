"""Paired actual ASR test of uncertain blank-skip verification in native TDT.
No extra encoder run, text guess or reference-driven recovery. Compare
original greedy and two bounded thresholds on exactly the same source
clock plan. Optionally apply prior recording-disjoint selection models.
"""
from pathlib import Path
import os,sys,time,json,tempfile,wave
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd();sys.path[:0]=[str(ROOT/p) for p in ('engine123','engine122','engine121','engine120','engine119','engine118','engine114','prior/speech')]+[str(APP/'engine'),str(APP)]
import numpy as np
import packed_target_plan as packing
import adaptive_dilation148 as dil
from vox_trial import native_pipeline,SR
from rawpair124 import fused
from local_overlap_fusion import local_merge
from overlap_metrics124 import overlap_metrics
from evidence124 import make,emit
from risk_recheck144 import Worker
import speaker139 as speaker
import sequence147 as seq

def model(cv):return (np.array(cv['mean']),np.array(cv['scale']),np.array(cv['coefficients']))
def trial(name,fmt,audio,ref,cv,scv):
    duration=len(audio)/SR;res=[]
    with tempfile.TemporaryDirectory() as d:
        folder=Path(d);t=time.monotonic();raw,_,_=native_pipeline(fmt,audio,folder,.20);turns=raw['diarization'];base=fused(raw['draft'],raw['conditioned'],turns);bt=time.monotonic()-t
        views={'native':dict(family='native',seconds=0.,words=raw['conditioned'],turns=turns,cores=[(0.,duration)])}
        tick=time.monotonic();p,ps=packing.plan(audio,turns,base,.36);wav,v,maps,vs=dil.virtual(audio,p);pt=time.monotonic()-tick
        cores=[(a/SR,b/SR) for q in maps for a,b in q['cores']];res.append(('baseline',base,bt,{}))
        with Worker(fmt,folder,'packed_worker150') as worker:
            for mode in ('soft-primed','probe2','probe4'):
                tick=time.monotonic();read=worker.read(wav,v,mode=mode);wd,rejected=dil.restore(read['words'],maps);out,_,fs=local_merge(base,wd,turns,cores,False);extra=pt+worker.boot+time.monotonic()-tick
                detail=dict(plan=vs,decodedSeconds=read['decodedSeconds'],blankJumpsChanged=read.get('blankJumpsChanged',0),skipFramesRevisited=read.get('skipFramesRevisited',0),fusion=fs,rejected=rejected)
                res.append((mode,out,bt+extra,detail));views[mode]=dict(family='packed',seconds=extra,words=wd,turns=turns,cores=cores);v2={'native':views['native'],mode:views[mode]}
                assert cv and name not in cv['trainingCases'] and name not in scv['trainingCases']
                tick=time.monotonic();a=speaker.candidates(out,turns,v2);o,ss=speaker.apply(out,a,model(cv),.57,.46,.10);res.append((mode+'-speaker',o,bt+extra+time.monotonic()-tick,dict(detail,speaker=ss)))
                tick=time.monotonic();a=seq.candidate_actions(out,turns,v2);o,s=seq.apply(out,turns,a,seq.probabilities(model(scv),a),.30,.70);ac=speaker.candidates(o,turns,v2);o,ss=speaker.apply(o,ac,model(cv),.57,.46,.10);res.append((mode+'-sequence-speaker',o,bt+extra+time.monotonic()-tick,dict(detail,sequence=s,speaker=ss)))
        for mode,out,elapsed,details in res:
            if mode!='baseline':elapsed+=worker.closeSeconds
            print('BLANK150_RESULT',json.dumps(dict(case=name,variant=mode,metrics=overlap_metrics(ref,out,turns),seconds=elapsed,speed=duration/elapsed,details=details)),flush=True)
        for k in views:
            if k!='native':views[k]['seconds']+=worker.closeSeconds
        emit(make(name,ref,base,turns,views,bt,duration))

if __name__=='__main__':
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
            failed+=1;print('BLANK150_FAILURE',name,type(e).__name__,str(e)[:500],flush=True);import traceback;traceback.print_exc()
    if failed:raise SystemExit(f'{failed} incomplete benchmark cases')
