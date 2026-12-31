"""Same native + posterior Rapid flow, with one conditioned model load.
Paired cold processes and alternating order; exact equality on every
emitted acoustic word and clock plus frozen final transcript. Only
aggregate metrics exported. Not a desktop queue measurement.
"""
from pathlib import Path
import os,sys,time,json,tempfile,wave,threading,queue,subprocess
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/p) for p in ('engine123','engine122','engine121','engine120','engine119','engine118','engine114','prior/speech')]+[str(APP/'engine'),str(APP)]
import numpy as np
import packed_target_plan as packing
import adaptive_dilation148 as dil
from posterior_mask_fast162 import prepare
from local_overlap_fusion import local_merge
from overlap_metrics124 import overlap_metrics
import sequence147 as seq
import speaker139 as sp
SR=packing.SR
def mdl(c):return tuple(np.asarray(c[k]) for k in ('mean','scale','coefficients'))
def plain(words):return [(w['text'],w['start'],w['end'],w.get('speaker')) for w in words]
def shared(fmt,folder,audio):
    from risk_recheck144 import Worker
    # Reuse the existing validated request/response client; only launch
    # differs. Each process receives one new recording in this experiment.
    class Shared(Worker):
        def __init__(self):
            self.folder=Path(folder).resolve();self.index=0;self.q=queue.Queue();self.proc=None;self.err=None
            tick=time.monotonic()
            assets=APP/'models/ultra121';draft=APP/'models'/('ultra-draft-u8' if fmt=='unsigned' else 'ultra-draft-lab')
            model=assets/('ultra-u8' if fmt=='unsigned' else 'ultra-int8')
            exe=ROOT/'engine123/hybrid/target/release/shared_native166.exe'
            pcm=self.folder/'native.pcm';out=self.folder/'native.json';audio.astype('<f4').tofile(pcm)
            try:
                self.err=(self.folder/'worker-error.log').open('wb')
                env=dict(os.environ,TM_RAW_ACTIVITY='1')
                self.proc=subprocess.Popen([str(x) for x in (exe,draft,model,assets/'nemotron-3-diarization/nemotron3_diar_v3.onnx',pcm,out,'.20','coverage',self.folder)],
                  stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.err,text=True,encoding='utf8',bufsize=1,env=env,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                def listen():
                    try:
                        for line in self.proc.stdout:
                            if line.startswith('TMWORKER '):self.q.put(json.loads(line.split(' ',1)[1]))
                    except Exception as e:self.q.put(dict(ok=False,error=type(e).__name__))
                    finally:self.q.put(dict(ok=False,error='worker disconnected'))
                self.thread=threading.Thread(target=listen,daemon=True);self.thread.start()
                ready=self.q.get(timeout=180)
                if not ready.get('ready'):raise RuntimeError('shared native worker failed to start')
                self.raw=json.loads(out.read_text());self.boot=time.monotonic()-tick;self.reused=bool(ready['reusedConditioned'])
            except BaseException:self.close();raise
    return Shared()
def acoustic(fmt,folder,audio,mode):
    from vox_trial import native_pipeline
    from rawpair124 import fused
    from risk_recheck144 import Worker
    start=time.monotonic()
    if mode=='shared':
        worker=shared(fmt,folder,audio);raw=worker.raw;native=worker.boot;load=0.;reused=worker.reused
    else:
        prior=os.environ.get('TM_RAW_ACTIVITY');os.environ['TM_RAW_ACTIVITY']='1'
        try:raw,_,_=native_pipeline(fmt,audio,folder,.20)
        finally:
            if prior is None:os.environ.pop('TM_RAW_ACTIVITY',None)
            else:os.environ['TM_RAW_ACTIVITY']=prior
        native=time.monotonic()-start
        worker=Worker(fmt,folder,'packed_worker158');load=worker.boot;reused=False
    try:
        tick=time.monotonic();turns=raw['diarization'];base=fused(raw['draft'],raw['conditioned'],turns)
        plan,ps=packing.plan(audio,turns,base,.36);wav,v,maps,vs=dil.virtual(audio,plan)
        cores=[(a/SR,b/SR) for q in maps for a,b in q['cores']]
        mask=prepare(raw,len(audio),turns,v,maps);planning=time.monotonic()-tick
        tick=time.monotonic();read=worker.read(wav,v,mode='posterior');wd,_=dil.restore(read['words'],maps);out,_,fs=local_merge(base,wd,turns,cores,False);readtime=time.monotonic()-tick
        views={'native':dict(family='native',seconds=0.,words=raw['conditioned'],turns=turns,cores=[(0.,len(audio)/SR)]),'packed':dict(family='packed',seconds=readtime,words=wd,turns=turns,cores=cores)}
        detail=dict(nativeSeconds=native,duplicateLoadSeconds=load,planningSeconds=planning,packedSeconds=readtime,reusedConditioned=reused,decodedSeconds=read['decodedSeconds'])
    finally:worker.close()
    return dict(raw=raw,base=base,wd=wd,out=out,views=views,detail=detail,cost=time.monotonic()-start)
def select(row,cv,scv):
    turn=row['raw']['diarization'];tick=time.monotonic()
    a=seq.candidate_actions(row['out'],turn,row['views']);o,s=seq.apply(row['out'],turn,a,seq.probabilities(mdl(scv),a),.30,.70)
    out,stats=sp.apply(o,sp.candidates(o,turn,row['views']),mdl(cv),.57,.46,.10)
    row['result']=out;row['cost']+=time.monotonic()-tick
    row['detail'].update(sequence=s,speaker=stats)
def equal(a,b):
    for k in ('draft','conditioned'):
        assert plain(a['raw'][k])==plain(b['raw'][k]),'native acoustic output changed: '+k
    for k in ('diarization','core','decode'):
        assert a['raw'][k]==b['raw'][k],'native clock changed: '+k
    p=np.asarray(a['raw']['rawActivity10ms']);q=np.asarray(b['raw']['rawActivity10ms'])
    assert p.shape==q.shape and np.array_equal(p,q),'native posterior changed'
    for k in ('base','wd','out','result'):
        assert plain(a[k])==plain(b[k]),'word or speaker changed: '+k
def test():
    w=dict(text='actual',start=0.,end=.2,speaker=0)
    raw=dict(draft=[w],conditioned=[w],diarization=[],core=[],decode=[],rawActivity10ms=[[.1,.2]])
    a=dict(raw=raw,base=[w],wd=[w],out=[w],result=[w]);equal(a,a)
    try:equal(a,dict(a,result=[dict(w,start=.1)]))
    except AssertionError:pass
    else:raise AssertionError('clock mismatch accepted')
    print('SHARED166_TESTS_PASS',flush=True)
def trial(name,fmt,audio,ref,cv,scv,index):
    routes=['separate','shared']
    if index%2:routes.reverse()
    rows={}
    for mode in routes:
        with tempfile.TemporaryDirectory() as d:
            row=acoustic(fmt,Path(d),audio,mode);select(row,cv,scv);rows[mode]=row
            print('SHARED166_RESULT',json.dumps(dict(case=name,variant=mode,metrics=overlap_metrics(ref,row['result'],row['raw']['diarization']),seconds=row['cost'],speed=len(audio)/SR/row['cost'],details=row['detail'])),flush=True)
    equal(rows['shared'],rows['separate'])
    print('SHARED166_EXACT',json.dumps(dict(case=name,reused=rows['shared']['detail']['reusedConditioned'],secondsSaved=rows['separate']['cost']-rows['shared']['cost'])),flush=True)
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
        except Exception as e:failed+=1;print('SHARED166_FAILURE',name,type(e).__name__,str(e)[:220],flush=True);import traceback;traceback.print_exc()
    if failed:raise SystemExit(f'{failed} incomplete or non-identical benchmark cases')
