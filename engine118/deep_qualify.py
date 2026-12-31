from pathlib import Path
import os,sys,json,time,base64,io,wave,shutil
import numpy as np
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/'engine118'),str(ROOT/'prior/speech'),str(APP/'engine'),str(APP)]
# Functions only, not the prior top-level lab.
exec((ROOT/'engine118/deep_trial.py').read_text().split("cache=APP/'models'\nskip=")[0])
from deep_guard import guarded
from speech_language import configure
cache=APP/'models';skip=int(os.environ['QA_SKIP'])
v=pair(skip,cache)
folder=prepare(cache,'deep-separator',1,lambda *_:None)['deep-separator']
model=load(folder/'mossformer2_ss_16k.onnx')
for seconds,db,delay in [(3.8,0,.12),(6.8,-5,.25),(10.5,-8,.4)]:
    n=int(seconds*16000)
    # For the longest selection, retain the ten seconds the fixture actually
    # contains, padding the tail identically before constructing the mixture.
    padded=[np.pad(x,(0,max(0,n-len(x)))) for x in v]
    x,ref=mix(padded,seconds,db,delay)
    t=time.monotonic()
    try:raw=separate(model,x)
    except ValueError:
        print('DEEP_QUAL118',json.dumps(dict(skip=skip,seconds=seconds,baseline=False,candidate=False,continuity=False)),flush=True);continue
    try:
        with voice_runtime.session():
            orig,sp=tracks(x,raw);h=voice_hints({'cache':cache},orig,sp)
            elapsed=time.monotonic()-t;t=time.monotonic()
            new,sp2,h2=guarded(dict(cache=cache,language='en',enhancement='deep-separate'),x,raw,orig,sp,h,tracks,voice_hints)
            # Non-English branch absolutely unchanged, without even a model call.
            other=guarded(dict(cache=cache,language='it',enhancement='deep-separate'),x,raw,orig,sp,h,tracks,voice_hints)
            assert other[0] is orig and other[1] is sp and other[2] is h
        a=scores(ref,orig);b=scores(ref,new)
        print('DEEP_QUAL118',json.dumps(dict(skip=skip,seconds=seconds,relative_db=db,baseline=True,candidate=True,
              old=a,new=b,change=[v-u for u,v in zip(a,b)],model_seconds=round(elapsed,3),
              guard_seconds=round(time.monotonic()-t,3),exact=np.array_equal(orig,new),hints=h2)),flush=True)
        # Never degrade either clean source by more than 1 dB.
        assert min(v-u for u,v in zip(a,b))>=-1
    except ReviewError:
        print('DEEP_QUAL118',json.dumps(dict(skip=skip,seconds=seconds,baseline=False,candidate=False)),flush=True)
# Actual app entry point comparison, including PCM data, independent recogniser,
# two-voice safety gate and preservation of non-English policy.
if skip==160:
    x,ref=mix(v,6.8,-3,.2)
    import overlap_review
    base=prepare(cache,'base.en',0,lambda *_:None)['base.en']
    from faster_whisper import WhisperModel
    configure('en','base.en')
    def load_asr():return WhisperModel(str(base),device='cpu',compute_type='int8',cpu_threads=2,local_files_only=True),'CPU INT8'
    req=dict(cache=str(cache),language='en',enhancement='deep-separate')
    with voice_runtime.session():
        baseline=overlap_review.compare(req,x,load_asr)
    # Apply exact production overlay; no changes to UI or prior separator subprocess.
    p=APP/'engine/overlap_review.py';s=p.read_text(encoding='utf8')
    needle='    hints = voice_hints(request, estimates, spans)'
    assert s.count(needle)==1
    p.write_text(s.replace(needle,needle+'\n    from deep_guard import guarded\n    estimates, spans, hints = guarded(request, audio, raw, estimates, spans, hints, tracks, voice_hints)'),encoding='utf8')
    import importlib
    importlib.reload(overlap_review)
    with voice_runtime.session():
        candidate=overlap_review.compare(req,x,load_asr)
    def pcm(result):
        xs=[]
        for e in result['estimates']:
            with wave.open(io.BytesIO(base64.b64decode(e['wav'])),'rb') as w:
                assert w.getnframes()==len(x) and w.getframerate()==16000 and w.getnchannels()==1
                xs.append(np.frombuffer(w.readframes(w.getnframes()),dtype='<i2').astype('f4')/32768)
        return np.stack(xs)
    a,b=scores(ref,pcm(baseline)),scores(ref,pcm(candidate))
    print('DEEP_API118',json.dumps(dict(old=a,new=b,hints_equal=[q['similarTo'] for q in baseline['estimates']]==[q['similarTo'] for q in candidate['estimates']],words=[[len(q['text'].split()) for q in z['estimates']] for z in (baseline,candidate)])),flush=True)
    assert min(v-u for u,v in zip(a,b))>=-1
    assert [q['similarTo'] for q in baseline['estimates']]==[q['similarTo'] for q in candidate['estimates']]
    # The baseline gate executes first, so solo cannot be promoted by refinement.
    for x in [v[0][:108800],v[1][:108800]]:
        with voice_runtime.session():
            try:overlap_review.compare(req,x,load_asr)
            except ReviewError:pass
            else:raise AssertionError('Single voice accepted')
    print('DEEP_API_SOLO118 PASS',flush=True)
