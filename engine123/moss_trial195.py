"""Quantized MossFormer2 separation paired with Conv-TasNet.
Identical real windows, source clock, speaker identity verification and
native decoder. Neither reference nor independently recorded channels
enter the inference pipeline. Download pinned research assets only.
"""
from pathlib import Path
import os,sys,time,json,tempfile,wave,hashlib,urllib.request
from collections import Counter
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/p) for p in ('engine123','engine122','engine121','engine120','engine119','engine118','engine114','prior/speech')]+[str(APP/'engine'),str(APP)]
import numpy as np
from pair_plan176 import plan_grouped
from packed_target_plan import SR
from shared166 import acoustic,select as primary_select
from isolator167 import enrollment,mask_section
from isolation170 import get_extractor
from pair_trial176 import load_model,infer,match_gain,test as pair_test
from hybrid_trial181 import provision as provision_noisy
from budget169 import verify
from lattice import key,mid
from local_overlap_fusion import overlap
from overlap_metrics124 import overlap_metrics
REPO='ipsilondev/MossFormer2-SS-16K-ONNX'
REV='abd8b1268dfded6b0e972ddae4c2dd6a3faf4f8a'
SHA='1776c854784a2400feb7582ac4e9f922073cd706cb4fd216c98abad937d642b1'
NAME='model.int8.onnx'
def provision_moss(folder):
    with urllib.request.urlopen(f'https://huggingface.co/api/models/{REPO}/revision/{REV}?blobs=true',timeout=60) as r:meta=json.load(r)
    assert meta['sha']==REV
    row=next(x for x in meta['siblings'] if x['rfilename']==NAME)
    n=int(row['size']);assert 0<n<100_000_000 and row['lfs']['sha256']==SHA
    h=hashlib.sha256();got=0
    with urllib.request.urlopen(f'https://huggingface.co/{REPO}/resolve/{REV}/{NAME}',timeout=180) as r,(folder/'moss.onnx').open('wb') as f:
        while chunk:=r.read(1024*1024):
            got+=len(chunk)
            if got>n:raise ValueError('model size overflow')
            h.update(chunk);f.write(chunk)
    assert got==n and h.hexdigest()==SHA
    print('MOSS195_MODEL_VERIFIED',got,flush=True)
def load_moss(path):
    import onnxruntime as ort
    ort.disable_telemetry_events()
    o=ort.SessionOptions();o.intra_op_num_threads=2;o.inter_op_num_threads=1;o.log_severity_level=3
    o.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
    s=ort.InferenceSession(str(path),sess_options=o,providers=['CPUExecutionProvider'])
    assert len(s.get_inputs())==1 and s.get_inputs()[0].name=='inputs'
    assert {q.name for q in s.get_outputs()}=={'spk0','spk1'}
    return s
def infer_moss(s,x):
    n=len(x);assert .32*SR<=n<=4.*SR and np.isfinite(x).all()
    width=s.get_inputs()[0].shape[-1]
    size=width if isinstance(width,int) else (n+31)//32*32
    assert n<=size<=4.8*SR,'model width cannot preserve source clock'
    p=np.pad(np.asarray(x,np.float32),(0,size-n))
    y=s.run(['spk0','spk1'],{'inputs':p[None]})
    assert len(y)==2 and all(a.ndim==2 and a.shape[0]==1 and n<=a.shape[1]<=size+32 and np.isfinite(a).all() for a in y)
    return np.stack([a[0,:n] for a in y]).astype(np.float32)
def run_route(name,path,model,profiles,labels,m,audio,turns,chosen,folder,draft,loader,separator):
    from overlap124 import identity
    from short_residual import residual_identity
    from vox_trial import native_read
    tick=time.monotonic();s=loader(path);stats=Counter();items=[]
    for q in chosen:
        l,r=q['l'],q['r'];pair=q['labels'];x=audio[l:r]
        if not all(w in profiles for w in pair):stats['noProfiles']+=1;continue
        y=separator(s,x);stats['attempted']+=1;stats['sourceSamples']+=len(x)
        z=match_gain(x,y)
        if z is None:stats['gainRejected']+=1;continue
        local=mask_section(m,l,r);mapping,sim=identity(model,z,local,labels,pair,profiles);method='both'
        if mapping is None:
            rescue=residual_identity(z,local,labels,pair,sim)
            if rescue is None:stats['identityRejected']+=1;continue
            mapping,_=rescue;method='short'
        assert sorted(mapping)==[0,1]
        stats['accepted']+=1;stats['rescued']+=int(method=='short')
        for index,who in enumerate(pair):
            cores=[(a/SR,b/SR) for a,b,w in q['cores'] if w==who]
            if not cores:continue
            src=z[mapping[index]].copy();peak=float(np.max(np.abs(src)))
            if peak<1.e-5:stats['silent']+=1;continue
            src*=min(8.,.5/peak);p=folder/(name+'-'+str(len(items))+'.pcm');src.astype('<f4').tofile(p)
            items.append(dict(path=str(p),start=l/SR,end=r/SR,speaker=who,margin=method,cores=cores))
    del s;extraction=time.monotonic()-tick
    t=time.monotonic();words,_=native_read(draft,items,folder);decode=time.monotonic()-t
    out=[]
    for w in words:
        if not key(w) or not overlap(w,turns):continue
        if any(w['speaker']==q['speaker'] and any(a<=mid(w)<b for a,b in q['cores']) for q in items):
            out.append({k:v for k,v in w.items() if k!='margin'})
    return out,[(a,b) for q in items for a,b in q['cores']],dict(stats,extractionSeconds=extraction,readSeconds=decode,selectedWords=len(out),speakerStreams=len(items))
def test():
    pair_test()
    class Input:
        shape=[1,'samples']
    class Fake:
        def get_inputs(self):return [Input()]
        def run(self,names,values):
            x=values['inputs'];return x*.7,x*.3
    a=np.linspace(-.1,.1,10001,dtype=np.float32);y=infer_moss(Fake(),a)
    assert y.shape==(2,len(a)) and np.allclose(y.sum(axis=0),a,atol=1e-7)
    print('MOSS195_TESTS_PASS',flush=True)
def trial(case,fmt,audio,ref,cv,scv,modeldir,index):
    from overlap124 import anchors
    duration=len(audio)/SR
    with tempfile.TemporaryDirectory() as d:
        folder=Path(d);row=acoustic(fmt,folder,audio,'shared');primary_select(row,cv,scv)
        primary=row['result'];raw=row['raw'];turns=raw['diarization'];views=row['views'];basecost=row['cost']
        def score(variant,out,seconds,detail):
            print('MOSS195_RESULT',json.dumps(dict(case=case,variant=variant,metrics=overlap_metrics(ref,out,turns),seconds=seconds,speed=duration/seconds,details=detail)),flush=True)
        score('shared-posterior',primary,basecost,row['detail'])
        t=time.monotonic();chosen,ps=plan_grouped(audio,turns,primary,raw,.18,False,pair_only=True,selection='optimal')
        labels,m,enrolled=enrollment(audio,turns,primary,raw);model=get_extractor(modeldir);profiles=anchors(model,audio,labels,m,enrolled);common=time.monotonic()-t
        draft=APP/'models'/('ultra-draft-u8' if fmt=='unsigned' else 'ultra-draft-lab')
        routes=['noisy','moss'];routes=routes[::-1] if index%2 else routes
        for name in routes:
            t=time.monotonic();ja,cores,stats=run_route(name,modeldir/(name+'.onnx'),model,profiles,labels,m,audio,turns,chosen,folder,draft,load_moss if name=='moss' else load_model,infer_moss if name=='moss' else infer)
            out,detail=verify(primary,ja,turns,cores,views,cv,scv)
            score(name+'-verified',out,basecost+common+time.monotonic()-t,dict(detail,stats=stats,plan=ps,profileSeconds=common,profiles=len(profiles)))
if __name__=='__main__':
    test()
    if '--test' in sys.argv:raise SystemExit(0)
    from fixtures import DIR
    from meeting_fixed import prepare as fixture
    from overlap124 import embedding_model
    import maptask
    cv=json.loads((ROOT/'engine123/speaker143-cv.json').read_text());scv=json.loads((ROOT/'engine123/sequence147-cv.json').read_text());fmt=os.environ['TM_INT_FORMAT'];failed=0
    cases=[('AMI-'+n,lambda n=n,s=s:fixture(n,DIR,s,120)) for n,s in (('ES2004a',780),('ES2011a',730),('ES2009a',1130))]+[('MapTask-'+c[0],lambda c=c:maptask.prepare(c,DIR,APP/'models'/'fixture-lab')) for c in maptask.DEV]
    with tempfile.TemporaryDirectory() as d:
        modeldir=Path(d);provision_noisy(modeldir);provision_moss(modeldir);first=embedding_model(modeldir);del first
        for i,(case,prep) in enumerate(cases):
            try:
                ref=prep()
                with wave.open(str(DIR/'meeting.wav'),'rb') as f:
                    assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,SR,2);audio=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(np.float32)/32768
                assert case not in cv[case]['trainingCases'] and case not in scv[case]['trainingCases']
                trial(case,fmt,audio,ref,cv[case],scv[case],modeldir,i)
            except Exception as e:failed+=1;print('MOSS195_FAILURE',case,type(e).__name__,str(e)[:220],flush=True);import traceback;traceback.print_exc()
    if failed:raise SystemExit(f'{failed} incomplete benchmark cases')

