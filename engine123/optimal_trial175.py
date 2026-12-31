"""Paired coverage and background grouping on fixed natural dev clips.
No reference-driven or user corrections. Deadline is best effort: upstream
can abort only between supported steps, not in the middle of an encoder.
"""
from pathlib import Path
import os,sys,time,json,tempfile,wave,subprocess,hashlib
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/p) for p in ('engine123','engine122','engine121','engine120','engine119','engine118','engine114','prior/speech')]+[str(APP/'engine'),str(APP)]
import numpy as np
from optimal175 import plan_grouped,budget,test as group_test,BACKGROUND,SR
from shared166 import acoustic,select
from budget169 import budget as old_budget
from pand159 import write_plan
from joint_verify168 import verify
from lattice import key,mid
from local_overlap_fusion import overlap
from overlap_metrics124 import overlap_metrics
def parse(lines,chosen,turns):
    words=[];done={}
    for line in lines:
        if line.startswith('D\t'):
            _,i,ms=line.split('\t');i=int(i);ms=float(ms)
            assert 0<=i<len(chosen) and i not in done and np.isfinite(ms) and ms>=0
            done[i]=ms/1000;continue
        i,s,a,b,n,mn,mean,t=line.split('\t',7);i,s,a,b,n=map(int,(i,s,a,b,n))
        assert i in done and 0<=i<len(chosen);q=chosen[i]
        assert s in q['labels'] and s!=BACKGROUND and 0<=a<=b<=int((q['r']-q['l'])*1000/SR) and 0<=n<=64
        w=dict(text=t,start=q['l']/SR+a/1000,end=q['l']/SR+b/1000,speaker=s)
        if n:
            mn=float(mn);mean=float(mean);assert 0<=mn<=mean<=1
            w['jointConfidence']=dict(count=n,minP=mn,meanP=mean)
        if key(w) and overlap(w,turns) and any(x/SR<=mid(w)<y/SR for x,y,z in q['cores'] if z==s):words.append(w)
    return words,done
def read(folder,audio,chosen,turns,deadline):
    if not chosen:return [],{},0.
    tick=time.monotonic()
    pcm=folder/'pand.pcm';plan=folder/'pand.plan';out=folder/'pand.words'
    exe=ROOT/'engine123/pand-build/bin/Release/pand_probe.exe';checkpoint=ROOT/'engine123/pand-model/Pandemonium-Q8_0.gguf'
    audio.astype('<f4').tofile(pcm);write_plan(plan,chosen)
    limit=0 if deadline is None else int(max(1.,1000*(deadline-time.monotonic()+tick)))
    proc=subprocess.run([exe,checkpoint,pcm,plan,out,str(limit)],stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,timeout=300)
    if proc.returncode:raise RuntimeError('joint adapter failed '+str(proc.returncode))
    words,done=parse(out.read_text(encoding='utf8').splitlines(),chosen,turns)
    return words,done,time.monotonic()-tick
def test():
    group_test()
    chosen=[dict(l=0,r=16000,labels=[0,63],cores=[(0,16000,0)])]
    turns=[dict(start=0.,end=1.,speaker=0),dict(start=0.,end=1.,speaker=1)]
    w,d=parse(['D\t0\t200','0\t0\t100\t400\t1\t.8\t.8\tyes'],chosen,turns)
    assert len(w)==1 and d=={0:.2}
    for bad in [['0\t0\t100\t400\t1\t.8\t.8\tyes'],['D\t0\t200','0\t63\t100\t400\t1\t.8\t.8\tyes']]:
        try:parse(bad,chosen,turns)
        except AssertionError:pass
        else:raise AssertionError('invalid/background word accepted')
    print('OPTIMAL175_PARSE_TESTS_PASS',flush=True)
def trial(name,fmt,audio,ref,cv,scv,index):
    duration=len(audio)/SR
    with tempfile.TemporaryDirectory() as d:
        folder=Path(d);row=acoustic(fmt,folder,audio,'shared');select(row,cv,scv)
        primary=row['result'];raw=row['raw'];turns=raw['diarization'];views=row['views'];primarycost=row['cost']
        def score(variant,out,seconds,detail):
            print('OPTIMAL175_RESULT',json.dumps(dict(case=name,variant=variant,metrics=overlap_metrics(ref,out,turns),seconds=seconds,speed=duration/seconds,details=detail)),flush=True)
        score('shared-posterior',primary,primarycost,row['detail'])
        cap=old_budget(duration,primarycost)[0]
        modes=['greedy','optimal','ambiguity-optimal'];modes=modes[index%3:]+modes[:index%3]
        cache={}
        for mode in modes:
            tick=time.monotonic()
            chosen,stats=plan_grouped(audio,turns,primary,raw,cap,False,selection=mode,views=views)
            # Identical source windows, masks and eligible target cores:
            # one measured inference suffices, no duplicated model work.
            # Preserve source order in each route (no deadline in this
            # fixed-budget paired comparison).
            plan=[{k:v for k,v in q.items() if k!='priority'} for q in chosen]
            signature=hashlib.sha256(json.dumps(plan,sort_keys=True,separators=(',',':')).encode()).digest()
            planning=time.monotonic()-tick
            reused=signature in cache
            if reused:ja,done,readtime=cache[signature]
            else:
                ja,done,readtime=read(folder,audio,chosen,turns,None)
                cache[signature]=(ja,done,readtime)
            assert len(done)==len(chosen)
            if ja and not any('jointConfidence' in w for w in ja):raise RuntimeError('native token mode has no confidence')
            jcores=[(a/SR,b/SR) for i in done for a,b,_ in chosen[i]['cores']]
            actual=sum((chosen[i]['r']-chosen[i]['l'])*len(chosen[i]['labels'])/SR for i in done)
            for policy in ('open','confidence','anchored'):
                t=time.monotonic();out,s=verify(primary,ja,turns,jcores,views,cv,scv,policy)
                seconds=primarycost+planning+readtime+time.monotonic()-t
                score(mode+'-'+policy,out,seconds,dict(s,joint=stats,completedWindows=len(done),actualSpeakerSeconds=actual,budgetFraction=cap,reusedIdenticalInference=reused,jointCandidateWords=len(ja),confidenceWords=sum('jointConfidence' in w for w in ja),jointReadSeconds=readtime))
if __name__=='__main__':
    test()
    if '--test' in sys.argv:raise SystemExit(0)
    from fixtures import DIR
    from meeting_fixed import prepare as fixture
    import maptask
    cv=json.loads((ROOT/'engine123/speaker143-cv.json').read_text());scv=json.loads((ROOT/'engine123/sequence147-cv.json').read_text());fmt=os.environ['TM_INT_FORMAT'];failed=0
    cases=[('AMI-'+n,lambda n=n,s=s:fixture(n,DIR,s,120)) for n,s in (('ES2004a',780),('ES2011a',730),('ES2009a',1130))]+[('MapTask-'+c[0],lambda c=c:maptask.prepare(c,DIR,APP/'models'/'fixture-lab')) for c in maptask.DEV]
    for i,(name,prep) in enumerate(cases):
        try:
            ref=prep()
            with wave.open(str(DIR/'meeting.wav'),'rb') as f:
                assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,SR,2);audio=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(np.float32)/32768
            assert name not in cv[name]['trainingCases'] and name not in scv[name]['trainingCases']
            trial(name,fmt,audio,ref,cv[name],scv[name],i)
        except Exception as e:failed+=1;print('OPTIMAL175_FAILURE',name,type(e).__name__,str(e)[:220],flush=True);import traceback;traceback.print_exc()
    if failed:raise SystemExit(f'{failed} incomplete benchmark cases')

