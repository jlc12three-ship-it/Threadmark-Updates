"""Recording-queue persistent model experiment; exact lexical regression gate.
Cold and warm read the same genuine windows, target rows and activity.
One-time model start charged to the first queue item; shutdown charged
separately and included as queue overhead. No reference in the worker.
"""
from pathlib import Path
import os,sys,time,json,tempfile,wave,subprocess,threading,queue
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/p) for p in ('engine123','engine122','engine121','engine120','engine119','engine118','engine114','prior/speech')]+[str(APP/'engine'),str(APP)]
import numpy as np
from cover177 import plan_grouped,SR
from select_trial173 import write_selected
from ctc_trial174 import parse
from combo_trial180 import read as cold_read
from shared166 import acoustic,select
from joint_verify168 import verify
from overlap_metrics124 import overlap_metrics
from audit185 import audit
def signature(words):
    return sorted((w.get('speaker') if w.get('speaker') is not None else -1,w['start'],w['end'],w['text'],json.dumps(w.get('jointConfidence'),sort_keys=True)) for w in words)
class Worker:
    def __init__(self):
        t=time.monotonic();self.q=queue.Queue();self.closed=False
        exe=ROOT/'engine123/pand-build/bin/Release/pand_probe.exe';checkpoint=ROOT/'engine123/pand-model/Pandemonium-Q8_0.gguf'
        self.p=subprocess.Popen([exe,'--worker',checkpoint],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,encoding='utf8',text=True,bufsize=1)
        self.thread=threading.Thread(target=self._reader,daemon=True);self.thread.start()
        try:
            if self.q.get(timeout=180)!='READY':raise RuntimeError('warm worker did not become ready')
        except BaseException:self.close(force=True);raise
        self.startup=time.monotonic()-t
    def _reader(self):
        try:
            for line in self.p.stdout:self.q.put(line.rstrip('\r\n'))
        finally:self.q.put('__EOF__')
    def read(self,folder,audio,chosen,turns,deadline=None):
        if not chosen:return [],[[],[]],{},0.
        t=time.monotonic();pcm=folder/'warm.pcm';plan=folder/'warm.plan';out=folder/'warm.words'
        audio.astype('<f4').tofile(pcm);write_selected(plan,chosen,True)
        ms=0 if deadline is None else int(max(1.,1000*(deadline-time.monotonic()+t)))
        parts=[str(pcm),str(plan),str(out),str(ms)]
        assert all('\t' not in x and '\n' not in x and '\r' not in x for x in parts)
        self.p.stdin.write('\t'.join(parts)+'\n');self.p.stdin.flush()
        try:status=self.q.get(timeout=300)
        except BaseException:self.close(force=True);raise
        if status!='DONE':raise RuntimeError('warm worker did not finish cleanly')
        words,paths,done=parse(out.read_text(encoding='utf8').splitlines(),chosen,turns)
        return words,paths,done,time.monotonic()-t
    def close(self,force=False):
        if self.closed:return 0.
        t=time.monotonic();self.closed=True
        if self.p.poll() is None:
            try:
                if force:self.p.terminate()
                else:self.p.stdin.write('QUIT\n');self.p.stdin.flush()
                self.p.wait(timeout=10)
            except (OSError,subprocess.TimeoutExpired):
                self.p.kill();self.p.wait(timeout=10)
        if self.p.stdin:self.p.stdin.close()
        if self.p.stdout:self.p.stdout.close()
        self.thread.join(timeout=2)
        return time.monotonic()-t
def test():
    x=[dict(text='test',start=0.,end=.2,speaker=1,jointConfidence=dict(minP=.5,meanP=.7,count=2))]
    assert signature(x)==signature(x[::-1])
    assert signature(x)!=signature([dict(x[0],speaker=0)])
    assert signature(x)!=signature([dict(x[0],jointConfidence=dict(minP=.4,meanP=.7,count=2))])
    print('WARM185_TESTS_PASS',flush=True)
def trial(case,fmt,audio,ref,cv,scv,w,index):
    duration=len(audio)/SR
    with tempfile.TemporaryDirectory() as d:
        folder=Path(d);row=acoustic(fmt,folder,audio,'shared');select(row,cv,scv)
        primary=row['result'];raw=row['raw'];turns=raw['diarization'];views=row['views'];basecost=row['cost']
        tick=time.monotonic();chosen,stats=plan_grouped(audio,turns,primary,raw,.50,False,'optimal',views,selected_only=True);chosen.sort(key=lambda q:q['priority']);planning=time.monotonic()-tick
        results={}
        for mode in (['cold','warm'] if index%2==0 else ['warm','cold']):
            if mode=='cold':ja,paths,done,rt=cold_read(folder,audio,chosen,turns,None,True)
            else:ja,paths,done,rt=w.read(folder,audio,chosen,turns)
            assert len(done)==len(chosen);jcores=[(a/SR,b/SR) for i in done for a,b,_ in chosen[i]['cores']]
            t=time.monotonic();out,detail=verify(primary,paths[1],turns,jcores,views,cv,scv,'open');fusion=time.monotonic()-t
            startup=w.startup if mode=='warm' and index==0 else 0.
            secs=basecost+planning+rt+fusion+startup
            # Diagnostic explicitly occurs after the transcript is frozen,
            # and its evaluation cost is excluded in both measured routes.
            ac=audit(ref,out,turns,dict(joint=paths[1],primary=primary),dict(joint=[(a/SR,b/SR,s) for i in done for a,b,s in chosen[i]['cores']]))
            results[mode]=(ja,paths,done,out,secs,rt,ac)
            print('WARM185_RESULT',json.dumps(dict(case=case,variant=mode,metrics=overlap_metrics(ref,out,turns),seconds=secs,speed=duration/secs,details=dict(detail,plan=stats,startupCharged=startup,jointReadSeconds=rt,diagnostic=ac))),flush=True)
        a,b=results['cold'],results['warm']
        acoustic_exact=signature(a[0])==signature(b[0]) and all(signature(x)==signature(y) for x,y in zip(a[1],b[1]))
        transcript_exact=signature(a[3])==signature(b[3])
        print('WARM185_EQUIVALENCE',json.dumps(dict(case=case,acousticExact=acoustic_exact,transcriptExact=transcript_exact,coldRead=a[5],warmRead=b[5],secondsSaved=a[4]-b[4])),flush=True)
        if not (acoustic_exact and transcript_exact):raise RuntimeError('warm state changed actual native output')
        return a[4],b[4]
if __name__=='__main__':
    test()
    if '--test' in sys.argv:raise SystemExit(0)
    from fixtures import DIR
    from meeting_fixed import prepare as fixture
    import maptask
    cv=json.loads((ROOT/'engine123/speaker143-cv.json').read_text());scv=json.loads((ROOT/'engine123/sequence147-cv.json').read_text());fmt=os.environ['TM_INT_FORMAT'];failed=0
    cases=[('AMI-'+n,lambda n=n,s=s:fixture(n,DIR,s,120)) for n,s in (('ES2004a',780),('ES2011a',730),('ES2009a',1130))]+[('MapTask-'+c[0],lambda c=c:maptask.prepare(c,DIR,APP/'models'/'fixture-lab')) for c in maptask.DEV]
    w=Worker();cold=warm=0.
    try:
        for i,(case,prep) in enumerate(cases):
            try:
                ref=prep()
                with wave.open(str(DIR/'meeting.wav'),'rb') as f:
                    assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,SR,2);audio=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(np.float32)/32768
                assert case not in cv[case]['trainingCases'] and case not in scv[case]['trainingCases']
                a,b=trial(case,fmt,audio,ref,cv[case],scv[case],w,i);cold+=a;warm+=b
            except Exception as e:failed+=1;print('WARM185_FAILURE',case,type(e).__name__,str(e)[:220],flush=True);import traceback;traceback.print_exc()
    finally:shutdown=w.close()
    if failed:raise SystemExit(f'{failed} incomplete benchmark cases')
    print('WARM185_QUEUE',json.dumps(dict(coldSeconds=cold,warmSeconds=warm+shutdown,shutdownSeconds=shutdown,coldSpeed=720/cold,warmSpeed=720/(warm+shutdown))),flush=True)
