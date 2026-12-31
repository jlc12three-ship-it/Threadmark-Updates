"""Paired actual six-clip research queues: cold isolated draft reader vs the
already retained native draft. Both retain primary draft + conditioned
models, perform same original isolated pair read and strict verification.
Exact real primary, recovered word clocks and final speaker outputs required.
"""
from pathlib import Path
import json,os,sys,time,tempfile,wave
from draft_queue211 import Queue,warm_acoustic,memory,ROOT,APP,SR,worker_path,test as queue_test
from shared166 import select,equal
from pair_plan176 import plan_grouped
from pair_read211 import run_route
from hybrid_trial181 import provision
from isolator167 import enrollment
from isolation170 import get_extractor
from budget169 import verify
from lattice import key,mid
from overlap_metrics124 import overlap_metrics
import numpy as np

def restore_rows(items,rows):
    assert len(rows)==len(items);out=[]
    for item,row in zip(items,rows):
        length=item['end']-item['start'];words=row['words']
        if abs(row['duration']-length)>.001:raise ValueError('draft audio duration mismatch')
        assert sum(len(key(w)) for w in words)==len(key(dict(text=row['text'])))
        for w in words:
            if not 0<=w['start']<=w['end']<=length+.5:raise ValueError('native target word outside window')
            if mid(w)<.18 or mid(w)>length-.18 or not key(w):continue
            out.append(dict(w,start=w['start']+item['start'],end=w['end']+item['start'],speaker=item['speaker'],margin=item['margin']))
    return out
class DraftQueue(Queue):
    def draft_read(self,model,items,temp):
        if not items:return [],0.
        t=time.monotonic();self.index+=1;i=self.index
        files=[]
        for x in items:
            p=Path(x['path']).resolve()
            if not p.is_relative_to(self.folder) or not p.is_file():raise ValueError('draft PCM outside scratch')
            files.append(str(p))
        payload=json.dumps(dict(id=i,command='draft-read',paths=files))
        if len(files)>64 or len(payload)>16000:raise ValueError('request bound')
        self.proc.stdin.write(payload+'\n');self.proc.stdin.flush();r=self.q.get(timeout=180)
        if r.get('id')!=i or not r.get('ok'):raise RuntimeError('retained draft request failed')
        v=r['result'];assert v['modelLoadSeconds']==0.
        out=restore_rows(items,v['results'])
        return out,time.monotonic()-t

def test():
    queue_test();assert worker_path().name=='warm_native211.exe'
    a=[dict(start=10.,end=11.,speaker=2,margin='both')];r=[dict(duration=1.,text='one two',words=[dict(text='one',start=.0,end=.1),dict(text='two',start=.42,end=.62)])]
    assert restore_rows(a,r)==[dict(text='two',start=10.42,end=10.62,speaker=2,margin='both')]
    try:restore_rows(a,[dict(r[0],duration=.8)])
    except ValueError:pass
    else:raise AssertionError('wrong audio clock accepted')
    print('DRAFTREAD211_TESTS_PASS',flush=True)

def one(q,mode,fmt,audio,cv,scv,modeldir,folder,case,index):
    from overlap124 import anchors
    row=warm_acoustic(q,audio);select(row,cv,scv)
    assert row['detail']['reusedDraft']==(index>0) and row['detail']['reusedAcrossRecordings']==(index>0)
    primary=row['result'];raw=row['raw'];turns=raw['diarization'];views=row['views'];t=time.monotonic()
    chosen,plan=plan_grouped(audio,turns,primary,raw,.18,False,pair_only=True,selection='optimal')
    labels,m,enrolled=enrollment(audio,turns,primary,raw);model=get_extractor(modeldir);profiles=anchors(model,audio,labels,m,enrolled)
    draft=APP/'models'/('ultra-draft-u8' if fmt=='unsigned' else 'ultra-draft-lab')
    words,cores,stats=run_route(mode,modeldir/'noisy.onnx',model,profiles,labels,m,audio,turns,chosen,folder,draft,q.draft_read if mode=='retained' else None)
    out,detail=verify(primary,words,turns,cores,views,cv,scv)
    cost=row['cost']+(time.monotonic()-t)
    return row,words,cores,out,cost,dict(detail,stats=stats,plan=plan,primarySeconds=row['cost'])

def compare(a,b):
    equal(a[0],b[0]);assert a[1:4]==b[1:4],'isolated word clocks/cores/final output changed'

def main():
    test()
    if '--test' in sys.argv:return
    if not worker_path().is_file():raise FileNotFoundError('retained draft worker missing before fixtures')
    from fixtures import DIR
    from meeting_fixed import prepare as fixture
    from overlap124 import embedding_model
    import maptask
    cv=json.loads((ROOT/'engine123/speaker143-cv.json').read_text());scv=json.loads((ROOT/'engine123/sequence147-cv.json').read_text());fmt=os.environ['TM_INT_FORMAT']
    cases=[('AMI-'+n,lambda n=n,s=s:fixture(n,DIR,s,120)) for n,s in (('ES2004a',780),('ES2011a',730),('ES2009a',1130))]+[('MapTask-'+c[0],lambda c=c:maptask.prepare(c,DIR,APP/'models'/'fixture-lab')) for c in maptask.DEV]
    data=[]
    for case,prep in cases:
        ref=prep()
        with wave.open(str(DIR/'meeting.wav'),'rb') as f:
            assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,SR,2);audio=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(np.float32)/32768
        assert case not in cv[case]['trainingCases'] and case not in scv[case]['trainingCases']
        data.append((case,audio,ref))
    saved={};rows=[]
    with tempfile.TemporaryDirectory() as m:
        modeldir=Path(m);provision(modeldir);p=embedding_model(modeldir);del p
        for mode in ('fresh','retained'):
            with tempfile.TemporaryDirectory() as d:
                folder=Path(d);q=DraftQueue(fmt,folder,True);total=0.;peak=0.;readseconds=0.;streams=0
                try:
                    for i,(case,audio,ref) in enumerate(data):
                        with tempfile.TemporaryDirectory(dir=folder) as c:
                            r=one(q,mode,fmt,audio,cv[case],scv[case],modeldir,Path(c),case,i)
                        if mode=='fresh':saved[case]=r
                        else:compare(saved[case],r)
                        if i==0:first=r
                        row,_,_,out,cost,detail=r;total+=cost;mem=memory(q.proc.pid);peak=max(peak,mem['peakMiB'] if mem else 0.);readseconds+=detail['stats']['readSeconds'];streams+=detail['stats']['speakerStreams']
                        rows.append(dict(case=case,variant=mode,metrics=overlap_metrics(ref,out,row['raw']['diarization']),seconds=cost,speed=len(audio)/SR/cost,details=dict(detail,memory=mem)))
                        print('DRAFTREAD211_CASE',json.dumps(dict(case=case,variant=mode,exact=mode=='retained',streams=detail['stats']['speakerStreams'])),flush=True)
                    case,audio,ref=data[0]
                    with tempfile.TemporaryDirectory(dir=folder) as c:again=one(q,mode,fmt,audio,cv[case],scv[case],modeldir,Path(c),case,len(data))
                    compare(first,again);print('DRAFTREAD211_REPEAT_EXACT',mode,flush=True)
                finally:close=q.close()
                elapsed=total+q.startup+close
                print('DRAFTREAD211_QUEUE',json.dumps(dict(variant=mode,cases=len(data),durationSeconds=720,seconds=elapsed,speed=720/elapsed,isolatedReadSeconds=readseconds,streams=streams,peakMiB=peak or None)),flush=True)
    for r in rows:print('DRAFTREAD211_RESULT',json.dumps(r),flush=True)
if __name__=='__main__':main()
