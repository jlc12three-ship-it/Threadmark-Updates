"""Paired real natural-overlap benchmark: reuse the proven native conditioned
model; spend only actual recovered time on existing 18.1 overlap recovery.
Identical primary output is required before comparing deadline-funded tails.
No references are consulted in planning or fusion. No raw words exported.
"""
from pathlib import Path
import os,sys,time,json,tempfile,wave
from native_queue191 import Queue,warm_acoustic,ROOT,APP,SR
from shared166 import acoustic,select,equal
from hybrid_trial181 import provision,run_route,test as hybrid_test
from cover177 import plan_grouped
from cover_trial177 import controller
from select_trial173 import read
from joint_verify168 import verify
from budget169 import verify as isolated_verify
from pair_plan176 import plan_grouped as pair_plan
from isolator167 import enrollment
from isolation170 import get_extractor
from overlap_metrics124 import overlap_metrics
import numpy as np

def recover(row,fmt,audio,cv,scv,modeldir,folder,extra=0.):
    """Charge queue startup to its first recording. Avoid planner/verify
    overhead on zero-headroom jobs. Total speed measured, not guaranteed."""
    primary=row['result'];raw=row['raw'];turns=raw['diarization'];views=row['views']
    basecost=row['cost']+extra;duration=len(audio)/SR
    cap,headroom=controller(duration,basecost)
    start=time.monotonic();deadline=start+headroom
    detail=dict(initialHeadroom=headroom,primarySeconds=basecost,jointWindows=0,jointCandidateWords=0)
    if headroom<1.5 or cap==0.:
        detail['skippedNoHeadroom']=1
        return primary,basecost+(time.monotonic()-start),detail
    chosen,stats=plan_grouped(audio,turns,primary,raw,cap,False,'optimal',views,selected_only=True)
    chosen.sort(key=lambda q:q['priority']);remain=deadline-time.monotonic()
    out=primary;detail['plan']=stats
    if chosen and remain>=1.5:
        ja,done,rt=read(folder,audio,chosen,turns,remain,True)
        jcores=[(a/SR,b/SR) for i in done for a,b,_ in chosen[i]['cores']]
        if ja:
            out,verify_stats=verify(primary,ja,turns,jcores,views,cv,scv,'confidence')
            detail['jointFusion']=verify_stats
        detail.update(jointWindows=len(done),jointCandidateWords=len(ja),jointReadSeconds=rt)
    detail['jointSeconds']=time.monotonic()-start
    if deadline-time.monotonic()>=2.5:
        from overlap124 import anchors
        now=time.monotonic()
        budget=min(.18,max(0.,(deadline-now-1.4)/(.30*duration)))
        plan,ps=pair_plan(audio,turns,out,raw,budget,False,selection='optimal',pair_only=True)
        plan.sort(key=lambda q:q['priority']);detail['residualPlan']=ps
        if plan and deadline-time.monotonic()>=2.2:
            labels,m,enrolled=enrollment(audio,turns,out,raw)
            model=get_extractor(modeldir);profiles=anchors(model,audio,labels,m,enrolled)
            draft=APP/'models'/('ultra-draft-u8' if fmt=='unsigned' else 'ultra-draft-lab')
            if deadline-time.monotonic()>=1.5:
                wd,cores,si=run_route('noisy',modeldir/'noisy.onnx',model,profiles,labels,m,audio,turns,plan,folder,draft,deadline)
                correction={}
                if wd:out,correction=isolated_verify(out,wd,turns,cores,views,cv,scv)
                detail.update(residual=si,isolatedFusion=correction)
        detail['residualSeconds']=time.monotonic()-now
    detail['headroomOverrun']=max(0.,time.monotonic()-deadline)
    return out,basecost+(time.monotonic()-start),detail

def test():
    hybrid_test()
    primary=[dict(text='test',start=0.,end=.2,speaker=0)]
    row=dict(result=primary,raw=dict(diarization=[]),views={},cost=24.)
    out,seconds,detail=recover(row,'unsigned',np.zeros(120*SR,dtype=np.float32),None,None,None,None)
    assert out is primary and seconds>=24 and detail['skippedNoHeadroom']==1
    row['cost']=21.
    out,seconds,detail=recover(row,'unsigned',np.zeros(120*SR,dtype=np.float32),None,None,None,None,.8)
    assert out is primary and seconds>=21.8 and detail['skippedNoHeadroom']==1
    # Large process uptime with a zero measured tick previously caused
    # subtractive cancellation on Windows; elapsed is formed first.
    from unittest.mock import patch
    with patch('time.monotonic',return_value=1.e9):
        out,seconds,detail=recover(row,'unsigned',np.zeros(120*SR,dtype=np.float32),None,None,None,None,.8)
        assert out is primary and seconds==row['cost']+.8 and detail['skippedNoHeadroom']==1
    print('WARM198_TESTS_PASS',flush=True)

def main():
    test()
    if '--test' in sys.argv:return
    from fixtures import DIR
    from meeting_fixed import prepare as fixture
    from overlap124 import embedding_model
    import maptask
    cv=json.loads((ROOT/'engine123/speaker143-cv.json').read_text());scv=json.loads((ROOT/'engine123/sequence147-cv.json').read_text());fmt=os.environ['TM_INT_FORMAT']
    cases=[('AMI-'+n,lambda n=n,s=s:fixture(n,DIR,s,120)) for n,s in (('ES2004a',780),('ES2011a',730),('ES2009a',1130))]+[('MapTask-'+c[0],lambda c=c:maptask.prepare(c,DIR,APP/'models'/'fixture-lab')) for c in maptask.DEV]
    with tempfile.TemporaryDirectory() as m,tempfile.TemporaryDirectory() as d:
        modeldir=Path(m);provision(modeldir);embedding=embedding_model(modeldir);del embedding
        worker=Queue(fmt,Path(d));totals=dict(cold=0.,warm=0.);rows=[]
        try:
            for i,(case,prep) in enumerate(cases):
                ref=prep()
                with wave.open(str(DIR/'meeting.wav'),'rb') as f:
                    assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,SR,2)
                    audio=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(np.float32)/32768
                assert case not in cv[case]['trainingCases'] and case not in scv[case]['trainingCases']
                primary={}
                for mode in (['cold','warm'] if i%2==0 else ['warm','cold']):
                    with tempfile.TemporaryDirectory() as tmp:
                        folder=Path(tmp)
                        row=warm_acoustic(worker,audio) if mode=='warm' else acoustic(fmt,folder,audio,'shared')
                        select(row,cv[case],scv[case]);primary[mode]=row
                        if mode=='warm':assert row['detail']['reusedAcrossRecordings']==(i>0)
                        extra=worker.startup if mode=='warm' and i==0 else 0.
                        out,seconds,detail=recover(row,fmt,audio,cv[case],scv[case],modeldir,folder,extra)
                        totals[mode]+=seconds
                        rows.append(dict(case=case,variant=mode,metrics=overlap_metrics(ref,out,row['raw']['diarization']),seconds=seconds,speed=len(audio)/SR/seconds,details=detail))
                equal(primary['cold'],primary['warm'])
                print('WARM198_PRIMARY_EXACT',json.dumps(dict(case=case,baselineSavedSeconds=primary['cold']['cost']-primary['warm']['cost'])),flush=True)
        finally:close=worker.close()
        # Don't export any per-recording text, audio or speaker embeddings.
        for r in rows:print('WARM198_RESULT',json.dumps(r),flush=True)
        total=totals['warm']+close
        print('WARM198_QUEUE',json.dumps(dict(cases=len(cases),durationSeconds=720,coldSeconds=totals['cold'],warmSeconds=total,warmStartupSeconds=worker.startup,warmShutdownSeconds=close,coldSpeed=720/totals['cold'],warmSpeed=720/total)),flush=True)

if __name__=='__main__':main()
