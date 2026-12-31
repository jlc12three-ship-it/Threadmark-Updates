"""Adaptive speaker spectral dictionary paired trial. Aggregate-only outputs."""
from pathlib import Path
import os,sys,time,json,tempfile,wave,hashlib,urllib.request
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='2'
from collections import Counter
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/p) for p in ('engine123','engine122','engine121','engine120','engine119','engine118','engine114','prior/speech')]+[str(APP/'engine'),str(APP)]
import numpy as np
from pair_plan176 import plan_grouped
import dict179 as adaptive
from packed_target_plan import SR
from shared166 import acoustic,select as primary_select
from isolator167 import enrollment,mask_section
from isolation170 import get_extractor
from budget169 import verify
from lattice import key,mid
from local_overlap_fusion import overlap
from overlap_metrics124 import overlap_metrics
MODELS={
 'clean':('welcomyou/convtasnet-libri2mix-16k-onnx','da50e0fa7789356790994bc898290134fef5d42d','convtasnet_16k.onnx',20154131,'22185d8e13bf5251c0eeab09e52099ac76c063cd9a5e5df1f5c242f535f6f151'),
 'noisy':('iamdgarcia/ConvTasNet_Libri2Mix_sepnoisy_16k-onnx','da34e6715813c8825f2b238977b35ebdf21e3c7e','convtasnet_sepnoisy_16k.onnx',20166704,'3fa85c7bb2537ced4bb7acb2ea91255c7d6b222fd3d0fae5088e8a3999a963fd')}
def provision(folder):
    for tag,(repo,rev,name,size,digest) in MODELS.items():
        if tag!='clean':continue
        dst=folder/(tag+'.onnx');h=hashlib.sha256();n=0
        with urllib.request.urlopen(f'https://huggingface.co/{repo}/resolve/{rev}/{name}',timeout=120) as r,dst.open('wb') as f:
            while chunk:=r.read(1024*1024):
                n+=len(chunk)
                if n>size:raise ValueError('unexpected model size')
                h.update(chunk);f.write(chunk)
        assert n==size and h.hexdigest()==digest
        print('DICT179_MODEL_VERIFIED',tag,n,flush=True)
def load_model(path):
    import onnxruntime as ort
    ort.disable_telemetry_events();o=ort.SessionOptions();o.intra_op_num_threads=2;o.inter_op_num_threads=1;o.log_severity_level=3
    o.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
    s=ort.InferenceSession(str(path),sess_options=o,providers=['CPUExecutionProvider'])
    assert len(s.get_inputs())==len(s.get_outputs())==1 and s.get_inputs()[0].name=='mixture'
    return s
def infer(s,x):
    assert SR*.32<=len(x)<=SR*18 and np.isfinite(x).all()
    n=len(x);p=np.pad(np.asarray(x,dtype=np.float32),(0,-n%32))
    y=np.asarray(s.run(None,{'mixture':p[None]})[0],np.float32)
    assert y.ndim==3 and y.shape[:2]==(1,2) and y.shape[2]>=n and y.shape[2]<=len(p)+32 and np.isfinite(y).all()
    return y[0,:,:n]
def match_gain(x,y):
    # Fit two real separated waveforms to the original mixture clock; no
    # synthetic or interpolated audio and no arbitrary timestamp offset.
    a=np.asarray(x,dtype=np.float64);b=np.asarray(y,dtype=np.float64)
    assert b.shape==(2,len(a)) and np.isfinite(b).all()
    gram=b@b.T;energy=np.diag(gram)
    if min(energy)<1.e-8:return None
    eta=1.e-4*float(np.max(energy));g=np.linalg.solve(gram+np.eye(2)*eta,b@a)
    if not np.isfinite(g).all() or np.max(np.abs(g))>8 or np.min(np.abs(g))<.02:return None
    z=b*g[:,None]
    # A denoiser may deliberately leave residual noise. Reject only an
    # effectively unrelated or degenerate pair; retain actual source gain.
    if np.mean((a-z.sum(axis=0))**2)>.8*np.mean(a*a):return None
    return z.astype(np.float32)
def test():
    from pair_plan176 import test as planner_test
    planner_test();adaptive.test()
    t=np.arange(SR)/SR;a=np.sin(2*np.pi*213*t)*.1;b=np.sin(2*np.pi*319*t)*.2;x=a+b
    y=match_gain(x,np.stack([a*2,-b*.5]))
    assert y is not None and np.max(np.abs(y.sum(axis=0)-x))<.001
    assert match_gain(x,np.stack([a,np.zeros_like(a)])) is None
    raw=dict(rawActivity10ms=np.full((12000,3),.8).tolist());turns=[dict(start=0.,end=8.,speaker=0),dict(start=1.,end=2.,speaker=1),dict(start=5.,end=7.,speaker=1),dict(start=5.,end=6.,speaker=2)]
    plan,_=plan_grouped(np.zeros(120*SR,np.float32),turns,[],raw,.24,False,pair_only=True)
    assert plan and all(len(q['labels'])==2 for q in plan)
    print('DICT179_TESTS_PASS',flush=True)
def run_route(name,path,model,profiles,labels,m,audio,turns,chosen,folder,draft,raw,dictionary,noise):
    from overlap124 import identity
    from short_residual import residual_identity
    from vox_trial import native_read
    tick=time.monotonic();s=load_model(path) if name=='clean' else None;stats=Counter();items=[]
    for q in chosen:
        l,r=q['l'],q['r'];pair=q['labels'];x=audio[l:r]
        if not all(w in profiles for w in pair):stats['noProfiles']+=1;continue
        stats['attempted']+=1;stats['sourceSamples']+=len(x)
        if s is not None:z=match_gain(x,infer(s,x))
        else:
            z=adaptive.separate(x,l,pair,raw,dictionary,noise,name)
            if z is None:stats['missingDictionary']+=1;continue
        if z is None:stats['gainRejected']+=1;continue
        local=mask_section(m,l,r);mapping,sim=identity(model,z,local,labels,pair,profiles);method='both'
        if mapping is None:
            rescue=residual_identity(z,local,labels,pair,sim)
            if rescue is None:stats['identityRejected']+=1;continue
            mapping,_=rescue;method='short'
        assert sorted(mapping)==[0,1]
        if name!='clean' and list(mapping)!=[0,1]:stats['identityDisagreement']+=1;continue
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
def trial(case,fmt,audio,ref,cv,scv,modeldir,index):
    from overlap124 import anchors
    duration=len(audio)/SR
    with tempfile.TemporaryDirectory() as d:
        folder=Path(d);row=acoustic(fmt,folder,audio,'shared');primary_select(row,cv,scv)
        primary=row['result'];raw=row['raw'];turns=raw['diarization'];views=row['views'];basecost=row['cost']
        def score(variant,out,seconds,detail):
            print('DICT179_RESULT',json.dumps(dict(case=case,variant=variant,metrics=overlap_metrics(ref,out,turns),seconds=seconds,speed=duration/seconds,details=detail)),flush=True)
        score('shared-posterior',primary,basecost,row['detail'])
        t=time.monotonic();chosen,ps=plan_grouped(audio,turns,primary,raw,.24,False,selection='optimal',pair_only=True)
        labels,m,enrolled=enrollment(audio,turns,primary,raw);model=get_extractor(modeldir);profiles=anchors(model,audio,labels,m,enrolled);common=time.monotonic()-t
        draft=APP/'models'/('ultra-draft-u8' if fmt=='unsigned' else 'ultra-draft-lab')
        t=time.monotonic();dictionary,noise,training=adaptive.enroll(audio,turns,raw,labels);traincost=time.monotonic()-t
        routes=['clean','free','activity'];routes=routes[index%3:]+routes[:index%3]
        for name in routes:
            t=time.monotonic();ja,cores,stats=run_route(name,modeldir/(name+'.onnx'),model,profiles,labels,m,audio,turns,chosen,folder,draft,raw,dictionary,noise)
            out,detail=verify(primary,ja,turns,cores,views,cv,scv)
            score(name+'-verified',out,basecost+common+time.monotonic()-t+(traincost if name!='clean' else 0.),dict(detail,stats=stats,plan=ps,profileSeconds=common,profiles=len(profiles),dictionaryTrainingFrames=training,dictionarySpeakers=len(dictionary),noiseDictionary=noise is not None,trainingSeconds=traincost if name!='clean' else 0.))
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
        modeldir=Path(d);provision(modeldir);first=embedding_model(modeldir);del first
        for i,(case,prep) in enumerate(cases):
            try:
                ref=prep()
                with wave.open(str(DIR/'meeting.wav'),'rb') as f:
                    assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,SR,2);audio=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(np.float32)/32768
                assert case not in cv[case]['trainingCases'] and case not in scv[case]['trainingCases']
                trial(case,fmt,audio,ref,cv[case],scv[case],modeldir,i)
            except Exception as e:failed+=1;print('DICT179_FAILURE',case,type(e).__name__,str(e)[:220],flush=True);import traceback;traceback.print_exc()
    if failed:raise SystemExit(f'{failed} incomplete benchmark cases')
