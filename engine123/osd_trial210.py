"""Actual paired deadline-funded independent powerset OSD with native-only
slot identity vs conservative waveform embedding fallback. Score the identical frozen natural development cases.
All added provisional words require real joint CTC confidence and known
speaker mapping; no reference enters the detector, planner or fusion."""
from pathlib import Path
import os,sys,time,json,tempfile,wave
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/p) for p in ('engine123','engine122','engine121','engine120','engine119','engine118','engine114','prior/speech')]+[str(APP/'engine'),str(APP)]
import numpy as np
from cover177 import plan_grouped,SR
from weak_trial190 import read,controller,test as old_test
from weak_activity190 import additions
from select_trial173 import targets
from local_overlap_fusion import overlap
from shared166 import acoustic,select
from joint_verify168 import verify
from overlap_metrics124 import overlap_metrics
from audit185 import audit
from osd210 import provision,propose,test as osd_test
from osd_identity210 import IdentityHook,test as identity_test
def test():
    old_test();osd_test();identity_test();print('OSDTRIAL210_TESTS_PASS',flush=True)
def trial(case,fmt,audio,ref,cv,scv,index,path):
    duration=len(audio)/SR
    with tempfile.TemporaryDirectory() as d:
        folder=Path(d);row=acoustic(fmt,folder,audio,'shared');select(row,cv,scv)
        primary=row['result'];raw=row['raw'];turns=raw['diarization'];views=row['views'];basecost=row['cost']
        def score(variant,out,seconds,detail):
            print('OSD210_RESULT',json.dumps(dict(case=case,variant=variant,metrics=overlap_metrics(ref,out,turns),seconds=seconds,speed=duration/seconds,details=detail)),flush=True)
        score('shared-posterior',primary,basecost,row['detail'])
        cap,headroom=controller(duration,basecost);routes=['independent','embedding'];routes=routes[::-1] if index%2 else routes
        for variant in routes:
            t=time.monotonic();deadline=t+headroom
            ext,hints,posterior,hstats=(turns,[],raw,dict(windows=0,proposedSpans=0,proposedSeconds=0.))
            if headroom<1.5 or cap==0.:
                score(variant+'-strict',primary,basecost+(time.monotonic()-t),dict(skippedNoHeadroom=1,headroom=headroom));continue
            hook=IdentityHook(audio,turns,primary,raw,path.parent,deadline) if variant=='embedding' else None
            ext,hints,posterior,hstats=propose(audio,raw,turns,path,deadline,hook)
            if hook is not None:hstats.update(hook.stats,embeddingSeconds=hook.cost)
            detection=time.monotonic()-t
            chosen,stats=plan_grouped(audio,ext,primary,posterior,cap,False,'optimal',views,selected_only=True);chosen.sort(key=lambda q:q['priority'])
            remaining=deadline-time.monotonic()
            if not chosen or remaining<1.5:ja,paths,done,rt=[],[[],[]],{},0.
            else:ja,paths,done,rt=read(folder,audio,chosen,ext,remaining,True)
            if ja and not all('jointConfidence' in w for w in ja):raise RuntimeError('missing actual native token confidence')
            jcores=[(a/SR,b/SR,s) for i in done for a,b,s in chosen[i]['cores']]
            words=paths[1];oldwords=[w for w in words if overlap(w,turns)]
            out,detail=verify(primary,oldwords,turns,[(a,b) for a,b,s in jcores],views,cv,scv,'open') if oldwords else (primary,{})
            result,new,astats=additions(out,words,turns,ext,hints,True)
            seconds=basecost+(time.monotonic()-t)
            diag=audit(ref,result,turns,dict(primary=primary,joint=words),dict(joint=jcores))
            score(variant+'-strict',result,seconds,dict(detail,planned=stats,completedWindows=len(done),actualSpeakerSeconds=sum((chosen[i]['r']-chosen[i]['l'])*len(targets(chosen[i]))/SR for i in done),headroom=headroom,jointReadSeconds=rt,detectionSeconds=detection,selectedWords=len(words),hints=hstats,counts=astats,diagnostic=diag))
if __name__=='__main__':
    test()
    if '--test' in sys.argv:raise SystemExit(0)
    from fixtures import DIR
    from meeting_fixed import prepare as fixture
    import maptask
    cv=json.loads((ROOT/'engine123/speaker143-cv.json').read_text());scv=json.loads((ROOT/'engine123/sequence147-cv.json').read_text());fmt=os.environ['TM_INT_FORMAT'];failed=0
    cases=[('AMI-'+n,lambda n=n,s=s:fixture(n,DIR,s,120)) for n,s in (('ES2004a',780),('ES2011a',730),('ES2009a',1130))]+[('MapTask-'+c[0],lambda c=c:maptask.prepare(c,DIR,APP/'models'/'fixture-lab')) for c in maptask.DEV]
    with tempfile.TemporaryDirectory() as d:
        path=provision(Path(d))
        from overlap124 import embedding_model
        first=embedding_model(path.parent);del first
        for i,(case,prep) in enumerate(cases):
            try:
                ref=prep()
                with wave.open(str(DIR/'meeting.wav'),'rb') as f:
                    assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,SR,2);audio=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(np.float32)/32768
                assert case not in cv[case]['trainingCases'] and case not in scv[case]['trainingCases']
                trial(case,fmt,audio,ref,cv[case],scv[case],i,path)
            except Exception as e:failed+=1;print('OSD210_FAILURE',case,type(e).__name__,str(e)[:220],flush=True);import traceback;traceback.print_exc()
    if failed:raise SystemExit(f'{failed} incomplete benchmark cases')
