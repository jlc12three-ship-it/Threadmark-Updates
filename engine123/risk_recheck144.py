"""Automatic confidence/gap verification with a persistent local decoder.
One primary time-dilated target read, then selectively revisit a small
budget of unresolved local overlap on alternate acoustics. Never rerun an
entire recording or count user corrections. 5x is a budget estimate, not
an enforced or advertised queue result.
"""
from pathlib import Path
import os,sys,time,json,tempfile,wave,subprocess,threading,queue
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/p) for p in ('engine123','engine122','engine121','engine120','engine119','engine118','engine114','prior/speech')]+[str(APP/'engine'),str(APP)]
import numpy as np
import overlap124 as core
from vox_trial import native_pipeline,SR
from rawpair124 import fused
import packed_target_plan as packing
from local_overlap_fusion import local_merge
import dilation136 as dil
import multisource143 as multi
from speaker139 import candidates,apply
from overlap_metrics124 import overlap_metrics
from evidence124 import make,emit

class Worker:
    def __init__(self,fmt,root,exe_name="packed_worker144"):
        self.folder=Path(root).resolve();self.index=0;self.q=queue.Queue();self.proc=None;self.err=None
        tick=time.monotonic()
        if exe_name not in ('packed_worker144','packed_worker150','packed_worker158','packed_worker163'):raise ValueError('unknown research worker')
        exe=ROOT/'engine123/hybrid/target/release'/(exe_name+'.exe')
        model=APP/'models/ultra121'/('ultra-u8' if fmt=='unsigned' else 'ultra-int8')
        try:
            self.err=(self.folder/'worker-error.log').open('wb')
            self.proc=subprocess.Popen([str(exe),str(model),'--worker',str(self.folder)],
                    stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.err,text=True,encoding='utf-8',
                    bufsize=1,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            def listen():
                try:
                    for line in self.proc.stdout:
                        if line.startswith('TMWORKER '):self.q.put(json.loads(line.split(' ',1)[1]))
                except Exception as e:self.q.put(dict(ok=False,error=type(e).__name__))
                finally:self.q.put(dict(ok=False,error='worker disconnected'))
            self.thread=threading.Thread(target=listen,daemon=True);self.thread.start()
            ready=self.q.get(timeout=90)
            if not ready.get('ready'):raise RuntimeError('conditioned worker failed to start')
            self.boot=time.monotonic()-tick
        except BaseException:self.close();raise
    def read(self,audio,plan,sig=None,mode='soft-primed'):
        if not plan['packs']:return dict(words=[],seconds=0.,decodedSeconds=0.,discarded=0,wallSeconds=0.)
        t=time.monotonic();self.index+=1;i=self.index
        pcm=self.folder/f'{i}.pcm';p=self.folder/f'{i}.json'
        audio.astype('<f4').tofile(pcm);p.write_text(json.dumps(plan))
        if sig is not None:sig.astype('<f4').tofile(p.with_suffix('.f32'))
        self.proc.stdin.write(json.dumps(dict(id=i,command='read',pcm=str(pcm),plan=str(p),mode=mode))+'\n');self.proc.stdin.flush()
        r=self.q.get(timeout=180)
        if r.get('id')!=i or not r.get('ok'):raise RuntimeError('conditioned worker request failed')
        v=r['result'];v['wallSeconds']=time.monotonic()-t
        assert v['decodedSeconds']<=sum(q['reservedSamples'] for q in plan['packs'])/SR+.001
        for w in v['words']:assert 0<=w['start']<=w['end']<=len(audio)/SR+.001
        return v
    def close(self):
        tick=time.monotonic()
        if self.proc is not None:
            try:
                if self.proc.poll() is None:
                    self.proc.stdin.write('{"command":"stop"}\n');self.proc.stdin.flush()
                    self.proc.stdin.close();self.proc.wait(timeout=8)
            except Exception:
                self.proc.kill();self.proc.wait(timeout=8)
            finally:
                if self.proc.stdout:self.proc.stdout.close()
        if self.err:self.err.close()
        self.closeSeconds=time.monotonic()-tick
    def __enter__(self):return self
    def __exit__(self,*a):self.close()

def residual_cap(length,elapsed,primary):
    # Reserve queue/merge overhead; this is deliberately more conservative
    # than 5x. Actual model wall speed varies with speaker count and CPU.
    headroom=length/5.25-elapsed
    rate=max(.050,primary['wallSeconds']/max(.1,primary['decodedSeconds']))
    cap=min(.16,max(0.,(headroom-1.75)/rate/length))
    return cap,headroom,rate

def trial(name,fmt,audio,ref,model,cv):
    length=len(audio)/SR
    with tempfile.TemporaryDirectory() as d:
        temp=Path(d);t=time.monotonic();raw,_,_=native_pipeline(fmt,audio,temp,.20)
        turns=raw['diarization'];base=fused(raw['draft'],raw['conditioned'],turns);bt=time.monotonic()-t
        views={'native':dict(family='native',seconds=0.,words=raw['conditioned'],turns=turns,cores=[(0.,length)])}
        t=time.monotonic();p,ps=packing.plan(audio,turns,base,.30);wav,v,maps,vs=dil.virtual_plan(audio,p);planning=time.monotonic()-t
        if not v['packs']:
            for mode in ('baseline','dilated-worker','risk-recheck','risk-speaker'):
                elapsed=bt+(planning if mode!='baseline' else 0.)
                print('RISK144_RESULT',json.dumps(dict(case=name,variant=mode,metrics=overlap_metrics(ref,base,turns),seconds=elapsed,speed=length/elapsed,details={'skipped':'no native overlap target'})),flush=True)
            return
        with Worker(fmt,temp) as worker:
            rd=worker.read(wav,v);tick=time.monotonic();words,rej=dil.restore(rd['words'],maps)
            cores=[(a/SR,b/SR) for q in maps for a,b in q['cores']]
            primary,alt,fs=local_merge(base,words,turns,cores,False)
            merge_t=time.monotonic()-tick
            primary_cost=bt+planning+worker.boot+rd['wallSeconds']+merge_t
            views['dilated']=dict(family='packed',seconds=planning+worker.boot+rd['wallSeconds']+merge_t,words=words,turns=turns,cores=cores)
            cap,headroom,rate=residual_cap(length,primary_cost,rd)
            second=list(primary);stats=dict(cap=cap,headroomSeconds=headroom,estimatedDecoderRtf=rate,workerLoadSeconds=worker.boot,primaryDecoded=rd['decodedSeconds'],primaryReadSeconds=rd['wallSeconds'])
            extra=0.
            if cap>=.045:
                tick=time.monotonic();q,qs=packing.plan(audio,turns,primary,cap);stats['residualPlan']=qs
                if q['packs']:
                    ep,sig,es=multi.enhance(audio,turns,primary,model,q);stats['enhancement']=es
                    spent=time.monotonic()-tick
                    predicted=qs['reservedSeconds']*rate
                    if predicted+spent+.35<headroom:
                        try:
                            rr=worker.read(audio,ep,sig);rc=[(a/SR,b/SR) for pack in ep['packs'] for pc in pack['pieces'] for a,b in pc['cores']]
                            second,_,rs=local_merge(primary,rr['words'],turns,rc,False)
                            stats['secondReadSeconds']=rr['wallSeconds'];stats['secondDecodedSeconds']=rr['decodedSeconds'];stats['fusion']=rs
                            views['residual']=dict(family='packed',seconds=0.,words=rr['words'],turns=turns,cores=rc)
                        except Exception as e:stats['fallback']=type(e).__name__
                    else:stats['skipped']='measured preparation consumed latency reserve'
                else:stats['skipped']='no admissible uncovered target'
                extra=time.monotonic()-tick
            else:stats['skipped']='no latency reserve'
            if 'residual' in views:views['residual']['seconds']=extra
            # Same pipeline, purely lexical-clock preserving speaker model;
            # this fit excludes the whole evaluated recording.
            tick=time.monotonic();acts=candidates(second,turns,views)
            mdl=(np.asarray(cv['mean']),np.asarray(cv['scale']),np.asarray(cv['coefficients']))
            third,ss=apply(second,acts,mdl,.57,.46,.10);speaker_t=time.monotonic()-tick
        primary_cost+=worker.closeSeconds;views['dilated']['seconds']+=worker.closeSeconds
        stats['workerCloseSeconds']=worker.closeSeconds
        # A different worker start/lifetime affects wall time; report
        # actual startup and all inference, not an estimated speed.
        for mode,out,elapsed,details in [('baseline',base,bt,{}),('dilated-worker',primary,primary_cost,fs),
                ('risk-recheck',second,primary_cost+extra,stats),('risk-speaker',third,primary_cost+extra+speaker_t,ss)]:
            print('RISK144_RESULT',json.dumps(dict(case=name,variant=mode,metrics=overlap_metrics(ref,out,turns),seconds=elapsed,speed=length/elapsed,details=details)),flush=True)
        emit(make(name,ref,base,turns,views,bt,length))

def test():
    cap,h,rate=residual_cap(120,18.,dict(wallSeconds=3.,decodedSeconds=40.))
    assert 0<cap<=.16 and h>0 and rate==.075
    cap,h,rate=residual_cap(120,25.,dict(wallSeconds=3.,decodedSeconds=40.))
    assert cap==0 and h<0
    print('RISK144_TESTS_PASS',flush=True)
if __name__=='__main__':
    test()
    from fixtures import DIR
    from meeting_fixed import prepare
    import maptask
    fmt=os.environ['TM_INT_FORMAT'];cv=json.loads((ROOT/'engine123'/'speaker143-cv.json').read_text())
    cases=[('AMI-'+n,lambda n=n,s=s:prepare(n,DIR,s,120)) for n,s in (('ES2004a',780),('ES2011a',730),('ES2009a',1130))]
    cases += [('MapTask-'+c[0],lambda c=c:maptask.prepare(c,DIR,APP/'models'/'fixture-lab')) for c in maptask.DEV]
    with tempfile.TemporaryDirectory() as d:
        model=core.embedding_model(Path(d));failed=0
        for name,prepare_case in cases:
            try:
                ref=prepare_case()
                with wave.open(str(DIR/'meeting.wav'),'rb') as f:
                    assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,SR,2)
                    audio=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(np.float32)/32768
                assert name not in cv[name]['trainingCases'];trial(name,fmt,audio,ref,model,cv[name])
            except Exception as e:
                failed+=1;print('RISK144_FAILURE',name,type(e).__name__,str(e)[:500],flush=True)
                import traceback;traceback.print_exc()
        if failed:raise SystemExit(f'{failed} incomplete benchmark cases')
