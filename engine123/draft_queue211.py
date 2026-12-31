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
def worker_path():return ROOT/'engine123/hybrid/target/release/warm_native211.exe'
class Queue:
    def __init__(self,fmt,folder,retain_draft):
        from risk_recheck144 import Worker
        # Reuse transport, request IDs and bounded file transport.
        self.folder=Path(folder).resolve();self.index=0;self.q=queue.Queue();self.proc=None;self.err=None
        self.read=Worker.read.__get__(self,Queue);self._close=Worker.close.__get__(self,Queue)
        tick=time.monotonic()
        assets=APP/'models/ultra121';draft=APP/'models'/('ultra-draft-u8' if fmt=='unsigned' else 'ultra-draft-lab');model=assets/('ultra-u8' if fmt=='unsigned' else 'ultra-int8')
        exe=worker_path()
        if not exe.is_file():raise FileNotFoundError('draft-read native worker was not built: '+exe.name)
        try:
            self.err=(self.folder/'queue-error.log').open('wb')
            self.proc=subprocess.Popen([str(x) for x in (exe,draft,model,assets/'nemotron-3-diarization/nemotron3_diar_v3.onnx','--queue',self.folder)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.err,text=True,encoding='utf8',bufsize=1,env=dict(os.environ,TM_RAW_ACTIVITY='1',TM_RETAIN_DRAFT='1' if retain_draft else '0'),creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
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
    detail=dict(nativeSeconds=native,planningSeconds=planning,packedSeconds=readtime,reusedConditioned=v['reusedConditioned'],reusedAcrossRecordings=v['reusedAcrossRecordings'],reusedDraft=v['reusedDraft'],draftRetained=v['draftRetained'],decodedSeconds=read['decodedSeconds'])
    return dict(raw=raw,base=base,wd=wd,out=out,views=views,detail=detail,cost=time.monotonic()-start)
def memory(pid):
    """Windows peak and current working set from actual worker, optional."""
    if os.name!='nt':return None
    import ctypes
    from ctypes import wintypes
    class Counters(ctypes.Structure):
        _fields_=[('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD)]+[(n,ctypes.c_size_t) for n in ('PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage')]
    k=ctypes.WinDLL('kernel32',use_last_error=True);p=ctypes.WinDLL('psapi',use_last_error=True)
    k.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD];k.OpenProcess.restype=wintypes.HANDLE
    k.CloseHandle.argtypes=[wintypes.HANDLE];k.CloseHandle.restype=wintypes.BOOL
    p.GetProcessMemoryInfo.argtypes=[wintypes.HANDLE,ctypes.POINTER(Counters),wintypes.DWORD];p.GetProcessMemoryInfo.restype=wintypes.BOOL
    h=k.OpenProcess(0x1000|0x0010,False,pid)
    if not h:return None
    try:
        c=Counters();c.cb=ctypes.sizeof(c)
        if p.GetProcessMemoryInfo(h,ctypes.byref(c),c.cb):
            return dict(workingMiB=c.WorkingSetSize/1048576,peakMiB=c.PeakWorkingSetSize/1048576)
    finally:k.CloseHandle(h)
    return None

def test():
    shared_test()
    assert worker_path().name=='warm_native211.exe'
    print('DRAFT201_TESTS_PASS',flush=True)

def main():
    test()
    if '--test' in sys.argv:return
    assert worker_path().is_file(),'dual native worker executable missing before fixture loading'
    from fixtures import DIR
    from meeting_fixed import prepare as fixture
    import maptask
    cv=json.loads((ROOT/'engine123/speaker143-cv.json').read_text());scv=json.loads((ROOT/'engine123/sequence147-cv.json').read_text());fmt=os.environ['TM_INT_FORMAT']
    cases=[('AMI-'+n,lambda n=n,s=s:fixture(n,DIR,s,120)) for n,s in (('ES2004a',780),('ES2011a',730),('ES2009a',1130))]+[('MapTask-'+c[0],lambda c=c:maptask.prepare(c,DIR,APP/'models'/'fixture-lab')) for c in maptask.DEV]
    # Read fixtures once locally. No data uploaded; both queues use
    # exactly same PCM/ref. Do not retain both worker executables at once
    # (resident memory of second could distort the control).
    data=[]
    for case,prep in cases:
        ref=prep()
        with wave.open(str(DIR/'meeting.wav'),'rb') as f:
            assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,SR,2)
            audio=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(np.float32)/32768
        assert case not in cv[case]['trainingCases'] and case not in scv[case]['trainingCases']
        data.append((case,audio,ref))
    results={};scores=[]
    for mode in ('conditioned','dual'):
        with tempfile.TemporaryDirectory() as d:
            q=Queue(fmt,Path(d),mode=='dual');total=0.;peak=0.;rs=[];first=None
            try:
                for i,(case,audio,ref) in enumerate(data):
                    row=warm_acoustic(q,audio);select(row,cv[case],scv[case]);total+=row['cost']
                    assert row['detail']['reusedAcrossRecordings']==(i>0)
                    assert row['detail']['reusedDraft']==(i>0 and mode=='dual')
                    assert row['detail']['draftRetained']==(mode=='dual')
                    if mode=='conditioned':results[case]=row
                    else:equal(results[case],row)
                    if i==0:first=(case,audio,row)
                    mem=memory(q.proc.pid)
                    if mem:peak=max(peak,mem['peakMiB'])
                    rs.append(dict(case=case,variant=mode,metrics=overlap_metrics(ref,row['result'],row['raw']['diarization']),seconds=row['cost'],speed=len(audio)/SR/row['cost'],details=dict(row['detail'],memory=mem)))
                    print('DRAFT201_CASE',json.dumps(dict(case=case,variant=mode,exact=mode=='dual',memory=mem)),flush=True)
                case,audio,row=first;again=warm_acoustic(q,audio);select(again,cv[case],scv[case]);equal(row,again)
                print('DRAFT201_REPEAT_EXACT',mode,flush=True)
            finally:close=q.close()
            scores.extend(rs)
            elapsed=total+q.startup+close
            print('DRAFT201_QUEUE',json.dumps(dict(variant=mode,cases=len(data),durationSeconds=720,workSeconds=total,startupSeconds=q.startup,shutdownSeconds=close,seconds=elapsed,speed=720/elapsed,peakMiB=peak or None)),flush=True)
    for r in scores:print('DRAFT201_RESULT',json.dumps(r),flush=True)
if __name__=='__main__':main()
