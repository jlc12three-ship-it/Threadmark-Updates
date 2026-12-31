"""Compare native Sherpa TDT individual vs bounded batch execution."""
from pathlib import Path
import sys,os,json,time,wave
import numpy as np
ROOT=Path(__file__).resolve().parents[2];APP=Path.cwd()
sys.path[:0]=[str(ROOT/'engine114'),str(ROOT/'prior/speech'),str(APP/'engine'),str(APP)]
from rapid_qa import ready
from fixtures import test_set,DIR
from meeting_fixture import prepare
from rapid_backend import RapidModel,aligned
from audit_speech import detect_speech,pad_speech
from transcription_overlap import rapid_plan
from speech_language import configure
ready()
case=os.getenv('QA_CASE','meeting')
lang='en' if case=='meeting' else 'sk'
if case=='meeting':prepare('ES2011a',DIR,'balanced')
else:test_set('sk_sk',175,skip=119)
loc='meeting' if case=='meeting' else 'sk_sk'
with wave.open(str(DIR/(loc+'.wav')),'rb') as f:
    assert f.getframerate()==16000 and f.getnchannels()==1
    audio=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype('f4')/32768
configure(lang,'rapid')
activity=detect_speech(audio,padding=0)
speech=pad_speech(activity,len(audio)/16000)
clips=[audio[round(a*16000):round(b*16000)] for a,b,s in rapid_plan(0,len(audio)/16000,speech,activity) if s]
# Warm up once; use identical unpadded native inputs and cycle order to avoid
# counting model load, cold caches, or Python GPU/CPU switching as a speedup.
reader=RapidModel(APP/'models/rapid',2).native
def decode(batch):
    output=[]
    begun=time.perf_counter()
    for i in range(0,len(clips),batch):
        streams=[]
        for clip in clips[i:i+batch]:
            s=reader.create_stream();s.accept_waveform(16000,clip);streams.append(s)
        if len(streams)==1:reader.decode_stream(streams[0])
        else:reader.decode_streams(streams)
        for stream in streams:
            r=stream.result
            output.append(dict(text=r.text,tokens=list(r.tokens),starts=list(r.timestamps),durations=list(r.durations),probs=list(r.ys_log_probs)))
    return time.perf_counter()-begun,output
decode(1)
baseline,a=decode(1)
for size in (2,4):
    try:
        seconds,b=decode(size)
    except (RuntimeError,AttributeError,ValueError,TypeError) as exc:
        print('BATCH117_UNAVAILABLE',size,type(exc).__name__,flush=True)
        continue
    # Native duration and token clock must be exactly equal; even score
    # rounding changes may affect fallback. No speed-only qualification.
    equal=a==b
    textmatch=all(x['text']==y['text'] for x,y in zip(a,b))
    timingmatch=all(x['starts']==y['starts'] and x['durations']==y['durations'] for x,y in zip(a,b))
    print('BATCH117',json.dumps(dict(case=case,batch=size,clips=len(clips),baseline=baseline,elapsed=seconds,speedup=baseline/seconds,exact=equal,textmatch=textmatch,timingmatch=timingmatch)),flush=True)
