"""Exact queue-level comparison of retained native conditioned model.
The draft and diarizer still load anew for each recording. Only the
conditioned recognizer persists, with target state reset. All cold/warm
native words, posterior, plan, recovered words and final labels must match.
"""
from pathlib import Path
import os,sys,time,json,tempfile,wave,subprocess,threading,queue
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/p) for p in ('engine123','engine122','engine121','engine120','engine119','engine118','engine114','prior/speech')]+[str(APP/'engine'),str(APP)]
import numpy as np
import packed_target_plan as packing
import adaptive_dilation148 as dil
from posterior_mask_fast162 import prepare
from local_overlap_fusion import local_merge
from overlap_metrics124 import overlap_metrics
from shared166 import acoustic,select,equal,test as shared_test
SR=packing.SR
class Queue:
    def __init__(self,fmt,folder):
        from risk_recheck144 import Worker
        # Reuse transport, request IDs and bounded file transport.
        self.folder=Path(folder).resolve();self.index=0;self.q=queue.Queue();self.proc=None;self.err=None
        self.read=Worker.read.__get__(self,Queue);self._close=Worker.close.__get__(self,Queue)
        tick=time.monotonic()
        assets=APP/'models/ultra121';draft=APP/'models'/('ultra-draft-u8' if fmt=='unsigned' else 'ultra-draft-lab');model=assets/('ultra-u8' if fmt=='unsigned' else 'ultra-int8')
        exe=ROOT/'engine123/hybrid/target/release/warm_native191.exe'
        try:
            self.err=(self.folder/'queue-error.log').open('wb')
            self.proc=subprocess.Popen([str(x) for x in (exe,draft,model,assets/'nemotron-3-diarization/nemotron3_diar_v3.onnx','--queue',self.folder)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.err,text=True,encoding='utf8',bufsize=1,env=dict(os.environ,TM_RAW_ACTIVITY='1'),creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            def listen():
                try:
                    for line in self.proc.stdout:
                        if line.startswith('TMWORKER '):self.q.put(json.loads(line.split(' ',1)[1]))
                except Exception as e:self.q.put(dict(ok=False,error=type(e).__name__))
                finally:self.q.put(dict(ok=False,error='worker disconnected'))
            self.thread=threading.Thread(target=listen,daemon=True);self.thread.start()
            if not self.q.get(timeout=90).get('ready'):raise RuntimeError('native queue failed to start')
            self.startup=time.monotonic()-tick
        except BaseException:self.close();raise
    def native(self,audio):
        t=time.monotonic();self.index+=1;i=self.index
        pcm=self.folder/f'native-{i}.pcm';out=self.folder/f'native-{i}.json';audio.astype('<f4').tofile(pcm)
        self.proc.stdin.write(json.dumps(dict(id=i,command='native',pcm=str(pcm),output=str(out)))+'\n');self.proc.stdin.flush()
        r=self.q.get(timeout=180)
        if r.get('id')!=i or not r.get('ok'):
            marks=[]
            for l in (self.folder/'queue-error.log').read_text(encoding='utf8',errors='replace').splitlines():
                if l.startswith('NATIVE191_PHASE ') and l[16:].replace('_','').isalpha():marks.append(l)
            print('NATIVE191_FAILURE_PHASES',marks[-18:],flush=True)
            raise RuntimeError('native queue request failed')
        v=r['result'];raw=json.loads(out.read_text(encoding='utf8'))
        pcm.unlink();out.unlink()
        return raw,v,time.monotonic()-t
    def close(self):
        self._close()
        if hasattr(self,'thread'):self.thread.join(timeout=2)
        return self.closeSeconds
def warm_acoustic(worker,audio):
    from rawpair124 import fused
    start=time.monotonic();raw,v,native=worker.native(audio);t=time.monotonic()
    turns=raw['diarization'];base=fused(raw['draft'],raw['conditioned'],turns)
    plan,ps=packing.plan(audio,turns,base,.36);wav,virtual,maps,vs=dil.virtual(audio,plan)
    cores=[(a/SR,b/SR) for q in maps for a,b in q['cores']]
    mask=prepare(raw,len(audio),turns,virtual,maps);planning=time.monotonic()-t
    t=time.monotonic();read=worker.read(wav,virtual,mode='posterior');wd,_=dil.restore(read['words'],maps);out,_,fs=local_merge(base,wd,turns,cores,False);readtime=time.monotonic()-t
    views={'native':dict(family='native',seconds=0.,words=raw['conditioned'],turns=turns,cores=[(0.,len(audio)/SR)]),'packed':dict(family='packed',seconds=readtime,words=wd,turns=turns,cores=cores)}
    detail=dict(nativeSeconds=native,planningSeconds=planning,packedSeconds=readtime,reusedConditioned=v['reusedConditioned'],reusedAcrossRecordings=v['reusedAcrossRecordings'],decodedSeconds=read['decodedSeconds'])
    return dict(raw=raw,base=base,wd=wd,out=out,views=views,detail=detail,cost=time.monotonic()-start)
def test():
    shared_test()
    print('NATIVE191_TESTS_PASS',flush=True)
def main():
    test()
    if '--test' in sys.argv:return
    from fixtures import DIR
    from meeting_fixed import prepare as fixture
    import maptask
    cv=json.loads((ROOT/'engine123/speaker143-cv.json').read_text());scv=json.loads((ROOT/'engine123/sequence147-cv.json').read_text());fmt=os.environ['TM_INT_FORMAT']
    cases=[('AMI-'+n,lambda n=n,s=s:fixture(n,DIR,s,120)) for n,s in (('ES2004a',780),('ES2011a',730),('ES2009a',1130))]+[('MapTask-'+c[0],lambda c=c:maptask.prepare(c,DIR,APP/'models'/'fixture-lab')) for c in maptask.DEV]
    with tempfile.TemporaryDirectory() as d:
        q=Queue(fmt,Path(d));failed=0;first=None;totals=dict(cold=0.,warm=0.);rows=[]
        try:
            for i,(case,prep) in enumerate(cases):
                ref=prep()
                with wave.open(str(DIR/'meeting.wav'),'rb') as f:
                    assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,SR,2);audio=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(np.float32)/32768
                assert case not in cv[case]['trainingCases'] and case not in scv[case]['trainingCases']
                result={}
                for mode in (['cold','warm'] if i%2==0 else ['warm','cold']):
                    if mode=='warm':row=warm_acoustic(q,audio)
                    else:
                        with tempfile.TemporaryDirectory() as e:row=acoustic(fmt,Path(e),audio,'shared')
                    select(row,cv[case],scv[case]);result[mode]=row
                    assert mode!='warm' or row['detail']['reusedAcrossRecordings']==(i>0)
                equal(result['cold'],result['warm'])
                if i==0:first=(case,audio.copy(),result['cold'])
                for mode,row in result.items():
                    seconds=row['cost'];totals[mode]+=seconds
                    rows.append(dict(case=case,variant=mode,metrics=overlap_metrics(ref,row['result'],row['raw']['diarization']),seconds=seconds,speed=len(audio)/SR/seconds,details=row['detail']))
                print('NATIVE191_EXACT',json.dumps(dict(case=case,matched=True,savedSeconds=result['cold']['cost']-result['warm']['cost'])),flush=True)
            # Repeat first item after another recording, verifying state
            # isolation. This extra diagnostic is excluded from both queues.
            case,audio,cold=first;again=warm_acoustic(q,audio);select(again,cv[case],scv[case]);equal(cold,again);print('NATIVE191_REPEAT_EXACT',flush=True)
        finally:close=q.close()
        for r in rows:print('NATIVE191_RESULT',json.dumps(r),flush=True)
        total=totals['warm']+q.startup+close
        print('NATIVE191_QUEUE',json.dumps(dict(cases=len(cases),durationSeconds=720,coldSeconds=totals['cold'],warmWorkSeconds=totals['warm'],warmStartupSeconds=q.startup,warmShutdownSeconds=close,warmSeconds=total,coldSpeed=720/totals['cold'],warmSpeed=720/total)),flush=True)
if __name__=='__main__':main()
