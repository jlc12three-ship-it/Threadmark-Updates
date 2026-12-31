"""Qualification of exact proposed English Deep patch; independent holdouts and solo/control cases."""
from pathlib import Path
import os,sys,json,time,base64,io,wave,importlib
import numpy as np
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/'engine118'),str(ROOT/'prior/speech'),str(APP/'engine'),str(APP)]
source=(ROOT/'engine118/deep_trial.py').read_text().split("cache=APP/'models'\nskip=")[0]
case=os.environ['QA_CASE'];split,skip=case.split('-');skip=int(skip)
if split=='test':source=source.replace("'dev.tsv'","'test.tsv'").replace("'audio/dev.tar.gz'","'audio/test.tar.gz'")
exec(source)
import overlap_review as old
from deep_patch import candidate
from speech_language import configure
cache=APP/'models';v=pair(skip,cache)
folder=prepare(cache,'deep-separator',1,lambda *_:None)['deep-separator']
model=load(folder/'mossformer2_ss_16k.onnx')
path=APP/'engine/overlap_review.py'
# Save old module by independent name so the unmodified policy remains callable.
import importlib.util
spec=importlib.util.spec_from_file_location('old_overlap',path);baseline=importlib.util.module_from_spec(spec);spec.loader.exec_module(baseline)
path.write_text(candidate(path),encoding='utf8');new=importlib.reload(old)
request=dict(cache=cache,language='en',enhancement='deep-separate')
def read_pair(x,raw,module,req):
    try:
        with voice_runtime.session():
            y,sp=module.tracks(x,raw);h=module.voice_hints(req,y,sp)
            if hasattr(module,'_guarded_refine'):y,sp,h=module._guarded_refine(req,x,raw,y,sp,h)
            return True,y
    except module.ReviewError:return False,raw
for seconds,db,offset in ([(6.8,0,.25),(9.5,-8,.35)] if split=='dev' else [(6.4,0,.2),(8,-5,.3),(10.5,-8,.4)]):
    n=int(seconds*16000);padded=[np.pad(x,(0,max(0,n-len(x)))) for x in v];x,ref=mix(padded,seconds,db,offset)
    try:raw=separate(model,x)
    except ValueError:
        print('SEP_GATE118',json.dumps(dict(case=case,kind='pair',seconds=seconds,continuity=False)),flush=True);continue
    a,s=read_pair(x,raw,baseline,request);t=time.monotonic();b,z=read_pair(x,raw,new,request);elapsed=time.monotonic()-t
    oldq=scores(ref,s);newq=scores(ref,z)
    print('SEP_GATE118',json.dumps(dict(case=case,kind='pair',seconds=seconds,db=db,base=a,candidate=b,old=oldq,new=newq,
       delta=[j-i for i,j in zip(oldq,newq)],retained=np.array_equal(s,z),guardSeconds=round(elapsed,3))),flush=True)
    assert not a or b
    if a and b:assert min(j-i for i,j in zip(oldq,newq))>=-1
    # Different language and Standard modes must be exactly the released gate and output.
    for treatment,locale in [('deep-separate','it'),('separate','en')]:
        req=dict(request,enhancement=treatment,language=locale)
        ca,sa=read_pair(x,raw,baseline,req);cb,sb=read_pair(x,raw,new,req)
        assert ca==cb and np.array_equal(sa,sb)
for i,solo in enumerate(v):
    x=solo[:int((6.8 if i==0 else 9.5)*16000)]
    try:raw=separate(model,x)
    except ValueError:continue
    a,_=read_pair(x,raw,baseline,request);b,_=read_pair(x,raw,new,request)
    print('SEP_GATE118',json.dumps(dict(case=case,kind='solo',reader=i,base=a,candidate=b)),flush=True)
    assert not b
# Actual compare includes local speech recognition and playback encoding.
if case=='dev-80':
    x,ref=mix(v,6.8,-3,.2)
    base=prepare(cache,'base.en',1,lambda *_:None)['base.en']
    from faster_whisper import WhisperModel
    configure('en','base.en')
    def load_asr():return WhisperModel(str(base),device='cpu',compute_type='int8',cpu_threads=2,local_files_only=True),'CPU INT8'
    with voice_runtime.session():orig=baseline.compare(request,x,load_asr)
    with voice_runtime.session():revised=new.compare(request,x,load_asr)
    def pcm(result):
        xs=[]
        for e in result['estimates']:
            with wave.open(io.BytesIO(base64.b64decode(e['wav'])),'rb') as w:
                assert w.getnframes()==len(x) and w.getframerate()==16000 and w.getnchannels()==1
                xs.append(np.frombuffer(w.readframes(w.getnframes()),dtype='<i2').astype('f4')/32768)
        return np.stack(xs)
    a,b=scores(ref,pcm(orig)),scores(ref,pcm(revised))
    assert min(j-i for i,j in zip(a,b))>=-1
    assert [q['similarTo'] for q in orig['estimates']]==[q['similarTo'] for q in revised['estimates']]
    print('SEP_API118',json.dumps(dict(old=a,new=b,hints_equal=True,words=[[len(q['text'].split()) for q in z['estimates']] for z in (orig,revised)])),flush=True)
    with voice_runtime.session():
        try:new.compare(request,v[0][:108800],load_asr)
        except new.ReviewError:print('SEP_API_SOLO118 PASS',flush=True)
        else:raise AssertionError('Single voice accepted by review API')
