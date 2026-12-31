"""Threadmark deadline-funded residual coverage. Same native target rows
and model, exact weighted interval planning, measured headroom only.
The source row cap is a safety bound, not a speed guarantee. The native
runtime decides which scheduled windows can finish before the deadline.
"""
from pathlib import Path
import os,sys,time,json,tempfile,wave,subprocess
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/p) for p in ('engine123','engine122','engine121','engine120','engine119','engine118','engine114','prior/speech')]+[str(APP/'engine'),str(APP)]
import numpy as np
from cover177 import plan_grouped,test as planner_test,SR
from select_trial173 import write_selected,targets,signature,test as adapter_test
from ctc_trial174 import parse,merge_observations,test as prefix_test
from shared166 import acoustic,select
from budget169 import budget as old_budget
from joint_verify168 import verify
from overlap_metrics124 import overlap_metrics
def read(folder,audio,chosen,turns,deadline,selective):
    if not chosen:return [],[[],[]],{},0.
    tick=time.monotonic()
    pcm=folder/'pand.pcm';plan=folder/'pand.plan';out=folder/'pand.words'
    exe=ROOT/'engine123/pand-build/bin/Release/pand_probe.exe';checkpoint=ROOT/'engine123/pand-model/Pandemonium-Q8_0.gguf'
    audio.astype('<f4').tofile(pcm);write_selected(plan,chosen,selective)
    limit=0 if deadline is None else int(max(1.,1000*(deadline-time.monotonic()+tick)))
    p=subprocess.run([exe,checkpoint,pcm,plan,out,str(limit)],stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,timeout=300)
    if p.returncode:raise RuntimeError('combined native adapter failed '+str(p.returncode))
    words,paths,done=parse(out.read_text(encoding='utf8').splitlines(),chosen,turns)
    return words,paths,done,time.monotonic()-tick
def controller(duration,primarycost):
    # Honor 5.25x with 0.5s margin for finishing/selection. An actual
    # native abort may overrun an indivisible encoder call. No launch for
    # a sub-1.5s budget (model setup cost can exceed that).
    headroom=max(0.,duration/5.25-primarycost-.5)
    return (.50 if headroom>=1.5 else 0.),headroom
def test():
    planner_test();adapter_test();prefix_test()
    assert controller(120,14.)[0]==.50
    assert controller(120,22.)[0]==0.
    assert controller(120,24.)==(0.,0.)
    print('COMBO180_TESTS_PASS',flush=True)
def trial(case,fmt,audio,ref,cv,scv,index):
    duration=len(audio)/SR
    with tempfile.TemporaryDirectory() as d:
        folder=Path(d);row=acoustic(fmt,folder,audio,'shared');select(row,cv,scv)
        primary=row['result'];raw=row['raw'];turns=raw['diarization'];views=row['views'];basecost=row['cost']
        def score(variant,out,seconds,detail):
            print('COMBO180_RESULT',json.dumps(dict(case=case,variant=variant,metrics=overlap_metrics(ref,out,turns),seconds=seconds,speed=duration/seconds,details=detail)),flush=True)
        score('shared-posterior',primary,basecost,row['detail'])
        cap,headroom=controller(duration,basecost)
        basecap=old_budget(duration,basecost)[0]
        routes=[('full-expanded',False,cap,headroom),('selected-expanded',True,cap,headroom)]
        routes=routes[index%2:]+routes[:index%2]
        for variant,sel,limit,deadline in routes:
            t=time.monotonic()
            chosen,stats=plan_grouped(audio,turns,primary,raw,limit,False,'optimal',views,selected_only=sel)
            if deadline is not None:chosen.sort(key=lambda q:q['priority'])
            remaining=None if deadline is None else max(0.,deadline-(time.monotonic()-t))
            # Do not launch a model if planning used the available margin.
            if remaining is not None and remaining<1.5:ja,paths,done,rt=[],[[],[]],{},0.
            else:ja,paths,done,rt=read(folder,audio,chosen,turns,remaining,sel)
            if deadline is None:assert len(done)==len(chosen)
            if ja and not all('jointConfidence' in w for w in ja):raise RuntimeError('missing actual native token confidence')
            jcores=[(a/SR,b/SR) for i in done for a,b,_ in chosen[i]['cores']]
            actual=sum((chosen[i]['r']-chosen[i]['l'])*(len(targets(chosen[i])) if sel else len(chosen[i]['labels']))/SR for i in done)
            equivalent=sum((chosen[i]['r']-chosen[i]['l'])*len(chosen[i]['labels'])/SR for i in done)
            actualrisk=sum(chosen[i]['riskMass'] for i in done)
            merged,added=merge_observations(ja,paths)
            jointcost=time.monotonic()-t
            variants=[('greedy-confidence',ja,'confidence'),('recall-confidence',paths[1],'confidence'),('union-confidence',merged,'confidence'),('recall-open',paths[1],'open'),('union-anchored',merged,'anchored')]
            for kind,words,policy in variants:
                start=time.monotonic();out,s=verify(primary,words,turns,jcores,views,cv,scv,policy)
                seconds=basecost+jointcost+time.monotonic()-start
                score(variant+'-'+kind,out,seconds,dict(s,planned=stats,completedWindows=len(done),actualSpeakerSeconds=actual,actualEquivalentSeconds=equivalent,actualRisk=actualrisk,budgetFraction=limit,headroom=deadline,jointReadSeconds=rt,jointCandidateWords=len(ja),prefixWords=len(paths[0]),recallWords=len(paths[1]),unionNovel=added,selectedWords=len(words),confidenceWords=sum('jointConfidence' in w for w in words)))
if __name__=='__main__':
    test()
    if '--test' in sys.argv:raise SystemExit(0)
    from fixtures import DIR
    from meeting_fixed import prepare as fixture
    import maptask
    cv=json.loads((ROOT/'engine123/speaker143-cv.json').read_text());scv=json.loads((ROOT/'engine123/sequence147-cv.json').read_text());fmt=os.environ['TM_INT_FORMAT'];failed=0
    cases=[('AMI-'+n,lambda n=n,s=s:fixture(n,DIR,s,120)) for n,s in (('ES2004a',780),('ES2011a',730),('ES2009a',1130))]+[('MapTask-'+c[0],lambda c=c:maptask.prepare(c,DIR,APP/'models'/'fixture-lab')) for c in maptask.DEV]
    for i,(case,prep) in enumerate(cases):
        try:
            ref=prep()
            with wave.open(str(DIR/'meeting.wav'),'rb') as f:
                assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,SR,2);audio=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(np.float32)/32768
            assert case not in cv[case]['trainingCases'] and case not in scv[case]['trainingCases']
            trial(case,fmt,audio,ref,cv[case],scv[case],i)
        except Exception as e:failed+=1;print('COMBO180_FAILURE',case,type(e).__name__,str(e)[:220],flush=True);import traceback;traceback.print_exc()
    if failed:raise SystemExit(f'{failed} incomplete benchmark cases')
