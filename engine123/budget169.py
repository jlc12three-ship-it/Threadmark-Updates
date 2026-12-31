"""Use proven single conditioned session to fund bounded joint recovery.
Measured primary wall time decides the speaker-duration budget. Speed
target is a conservative estimate; actual end-to-end timing is reported.
No deadline guarantee, user correction, reference-driven selection, or
ordinary dialogue reprocessing.
"""
from pathlib import Path
import os,sys,time,json,tempfile,wave,math
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/p) for p in ('engine123','engine122','engine121','engine120','engine119','engine118','engine114','prior/speech')]+[str(APP/'engine'),str(APP)]
import numpy as np
from shared166 import acoustic,select
from residual164 import plan_residual
from pand159 import read_joint,mdl
from lattice import key,mid
from local_overlap_fusion import local_merge
from overlap_metrics124 import overlap_metrics
import sequence147 as seq
import speaker139 as sp
SR=16000
def budget(length,elapsed):
    assert length>0 and elapsed>=0
    # Prior observed 16.4 model wall / selected speaker-seconds was
    # 0.19–0.31. Budget 0.32s per speaker-second and 1.0s fixed overhead,
    # plus 0.5s for planning/selection. Reserve a 5.25x aspiration margin.
    headroom=length/5.25-elapsed
    cap=min(.25,max(0.,(headroom-1.5)/(.32*length)))
    # Do not launch a heavyweight model for less than 3 speaker-seconds.
    return (cap if cap*length>=3. else 0.),headroom
def test():
    assert budget(120,11.)[0]==.25
    assert 0<budget(120,15.)[0]<.25
    assert budget(120,24.)[0]==0
    assert budget(120,20.)[0]<budget(120,14.)[0]
    print('BUDGET169_TESTS_PASS',flush=True)
def verify(primary,ja,turns,jcores,views,cv,scv):
    merged,_,fs=local_merge(primary,ja,turns,jcores,False)
    jview={'joint':dict(family='packed',seconds=0.,words=ja,turns=turns,cores=jcores)}
    a=seq.candidate_actions(merged,turns,jview);out,s=seq.apply(merged,turns,a,seq.probabilities(mdl(scv),a),.30,.70)
    eligible={i for i,w in enumerate(out) if any(a<=mid(w)<b for a,b in jcores) and any(key(w)==key(q) and abs(mid(w)-mid(q))<=.40 for q in ja)}
    actions=[a for a in sp.candidates(out,turns,dict(views,**jview)) if a['index'] in eligible]
    out,ss=sp.apply(out,actions,mdl(cv),.57,.46,.10)
    return out,dict(fusion=fs,sequence=s,speaker=ss)
def trial(name,fmt,audio,ref,cv,scv):
    duration=len(audio)/SR
    with tempfile.TemporaryDirectory() as d:
        folder=Path(d);row=acoustic(fmt,folder,audio,'shared');select(row,cv,scv)
        primary=row['result'];raw=row['raw'];turns=raw['diarization'];views=row['views'];primarycost=row['cost']
        def score(variant,out,seconds,detail):
            print('BUDGET169_RESULT',json.dumps(dict(case=name,variant=variant,metrics=overlap_metrics(ref,out,turns),seconds=seconds,speed=duration/seconds,details=detail)),flush=True)
        score('shared-posterior',primary,primarycost,row['detail'])
        cap,headroom=budget(duration,primarycost)
        tick=time.monotonic();chosen,jstats=plan_residual(audio,turns,primary,raw,cap)
        ja,jread=read_joint(folder,audio,chosen,turns);jcores=[(a/SR,b/SR) for q in chosen for a,b,_ in q['cores']]
        out,s=verify(primary,ja,turns,jcores,views,cv,scv)
        score('shared-budgeted-joint',out,primarycost+time.monotonic()-tick,dict(s,joint=jstats,estimatedHeadroom=headroom,budgetFraction=cap,jointCandidateWords=len(ja),jointReadSeconds=jread))
if __name__=='__main__':
    test()
    if '--test' in sys.argv:raise SystemExit(0)
    from fixtures import DIR
    from meeting_fixed import prepare as fixture
    import maptask
    cv=json.loads((ROOT/'engine123/speaker143-cv.json').read_text());scv=json.loads((ROOT/'engine123/sequence147-cv.json').read_text());fmt=os.environ['TM_INT_FORMAT'];failed=0
    cases=[('AMI-'+n,lambda n=n,s=s:fixture(n,DIR,s,120)) for n,s in (('ES2004a',780),('ES2011a',730),('ES2009a',1130))]+[('MapTask-'+c[0],lambda c=c:maptask.prepare(c,DIR,APP/'models'/'fixture-lab')) for c in maptask.DEV]
    for name,prep in cases:
        try:
            ref=prep()
            with wave.open(str(DIR/'meeting.wav'),'rb') as f:
                assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,SR,2);audio=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(np.float32)/32768
            assert name not in cv[name]['trainingCases'] and name not in scv[name]['trainingCases']
            trial(name,fmt,audio,ref,cv[name],scv[name])
        except Exception as e:failed+=1;print('BUDGET169_FAILURE',name,type(e).__name__,str(e)[:220],flush=True);import traceback;traceback.print_exc()
    if failed:raise SystemExit(f'{failed} incomplete benchmark cases')
