"""Paired coverage and background grouping on fixed natural dev clips.
No reference-driven or user corrections. Deadline is best effort: upstream
can abort only between supported steps, not in the middle of an encoder.
"""
from pathlib import Path
import os,sys,time,json,tempfile,wave,subprocess
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/p) for p in ('engine123','engine122','engine121','engine120','engine119','engine118','engine114','prior/speech')]+[str(APP/'engine'),str(APP)]
import numpy as np
from group171 import plan_grouped,budget,test as group_test,BACKGROUND,SR
from shared166 import acoustic,select
from budget169 import budget as old_budget
from pand159 import write_plan
from joint_verify168 import verify
from group_trial171 import parse as parse_greedy
from lattice import key,mid
from local_overlap_fusion import overlap
from overlap_metrics124 import overlap_metrics
def parse(lines,chosen,turns):
    common=[];p=[[],[]]
    for line in lines:
        if line.startswith('D\t'):
            common.append(line)
            for v in p:v.append(line)
        elif line.startswith('A\t'):
            marker,k,rest=line.split('\t',2);k=int(k);assert k in (0,1);p[k].append(rest)
        else:common.append(line)
    greedy,done=parse_greedy(common,chosen,turns)
    paths=[]
    for v in p:
        words,d=parse_greedy(v,chosen,turns);assert d==done
        paths.append(words)
    return greedy,paths,done
def merge_observations(greedy,paths):
    # Acoustic alternatives share an encoder. They are NOT independent
    # votes. Keep one actual word per same identity/near clock; do not
    # count the same lexical event twice.
    out=list(greedy);added=0
    for v in paths:
        for w in v:
            if any(q['speaker']==w['speaker'] and key(q)==key(w) and abs(mid(q)-mid(w))<=.28 for q in out):continue
            c=w.get('jointConfidence',{})
            if c.get('minP',0.)<.10 or c.get('meanP',0.)<.25:continue
            out.append(w);added+=1
    return out,added
def read(folder,audio,chosen,turns,deadline):
    if not chosen:return [],[[],[]],{},0.
    tick=time.monotonic()
    pcm=folder/'pand.pcm';plan=folder/'pand.plan';out=folder/'pand.words'
    exe=ROOT/'engine123/pand-build/bin/Release/pand_probe.exe';checkpoint=ROOT/'engine123/pand-model/Pandemonium-Q8_0.gguf'
    audio.astype('<f4').tofile(pcm);write_plan(plan,chosen)
    limit=0 if deadline is None else int(max(1.,1000*(deadline-time.monotonic()+tick)))
    proc=subprocess.run([exe,checkpoint,pcm,plan,out,str(limit)],stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,timeout=300)
    if proc.returncode:raise RuntimeError('CTC alternate adapter failed '+str(proc.returncode))
    words,paths,done=parse(out.read_text(encoding='utf8').splitlines(),chosen,turns)
    return words,paths,done,time.monotonic()-tick
def test():
    group_test()
    chosen=[dict(l=0,r=16000,labels=[0,1],cores=[(0,16000,0)])]
    turns=[dict(start=0.,end=1.,speaker=0),dict(start=0.,end=1.,speaker=1)]
    g,p,d=parse(['D\t0\t200','0\t0\t100\t400\t1\t.8\t.8\tyes','A\t0\t0\t0\t110\t410\t1\t.7\t.8\tyes','A\t1\t0\t0\t500\t800\t1\t.5\t.6\tno'],chosen,turns)
    assert len(g)==1 and [len(v) for v in p]==[1,1] and d=={0:.2}
    m,n=merge_observations(g,p);assert len(m)==2 and n==1
    assert merge_observations(g,[p[0]])[1]==0
    print('CTC174_PARSE_TESTS_PASS',flush=True)
def trial(name,fmt,audio,ref,cv,scv,index):
    duration=len(audio)/SR
    with tempfile.TemporaryDirectory() as d:
        folder=Path(d);row=acoustic(fmt,folder,audio,'shared');select(row,cv,scv)
        primary=row['result'];raw=row['raw'];turns=raw['diarization'];views=row['views'];primarycost=row['cost']
        def score(variant,out,seconds,detail):
            print('CTC174_RESULT',json.dumps(dict(case=name,variant=variant,metrics=overlap_metrics(ref,out,turns),seconds=seconds,speed=duration/seconds,details=detail)),flush=True)
        score('shared-posterior',primary,primarycost,row['detail'])
        # Same actual joint windows, all paths from the same encoder and
        # CTC projection. Primary cost and entire native read charged to
        # every variant, with no claimed cost for an unmeasured greedy-only path.
        tick=time.monotonic();cap=.25
        chosen,stats=plan_grouped(audio,turns,primary,raw,cap,False)
        ja,paths,done,readtime=read(folder,audio,chosen,turns,None)
        assert len(done)==len(chosen)
        if ja and not any('jointConfidence' in w for w in ja):raise RuntimeError('native token mapping missing')
        jcores=[(a/SR,b/SR) for i in done for a,b,_ in chosen[i]['cores']]
        jointcost=time.monotonic()-tick
        merged,added=merge_observations(ja,paths)
        variants=[('greedy-open',ja,'open'),('greedy-confidence',ja,'confidence'),('prefix-open',paths[0],'open'),('prefix-recall-open',paths[1],'open'),('union-open',merged,'open'),('union-confidence',merged,'confidence'),('union-anchored',merged,'anchored')]
        for variant,words,policy in variants:
            t=time.monotonic();out,s=verify(primary,words,turns,jcores,views,cv,scv,policy)
            seconds=primarycost+jointcost+time.monotonic()-t
            score(variant,out,seconds,dict(s,joint=stats,completedWindows=len(done),greedyWords=len(ja),prefixWords=len(paths[0]),recallWords=len(paths[1]),unionNovel=added,selectedWords=len(words),confidenceWords=sum('jointConfidence' in w for w in words),jointReadSeconds=readtime))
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
        except Exception as e:failed+=1;print('CTC174_FAILURE',name,type(e).__name__,str(e)[:220],flush=True);import traceback;traceback.print_exc()
    if failed:raise SystemExit(f'{failed} incomplete benchmark cases')

