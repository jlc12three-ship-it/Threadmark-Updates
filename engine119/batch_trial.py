"""Measure actual native recognizer batching vs individual decode, exact token/timestamp parity."""
from pathlib import Path
import os,sys,json,time,wave
import numpy as np
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/'engine119'),str(ROOT/'engine118'),str(ROOT/'engine114'),str(ROOT/'prior/speech'),str(APP/'engine'),str(APP)]
from rapid_qa import ready
from fixtures import test_set,DIR
from rapid_backend import RapidModel,aligned
from speech_language import configure
test_set('en_us',185,skip=85);ready();configure('en','rapid')
with wave.open(str(DIR/'en_us.wav'),'rb') as f:
    assert f.getframerate()==16000 and f.getsampwidth()==2
    audio=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype('f4')/32768
from model_cache import installed
p=installed(APP/'models','rapid')
if p is None:
    print('cache dir',os.listdir(APP/'models'));raise RuntimeError('ready did not install Rapid at expected path')
r=RapidModel(p,4)
chunks=[audio[round(a*16000):round(min(a+30,len(audio)/16000)*16000)] for a in (0,25,50,75,100,125,150)]
def decode(batch):
    start=time.monotonic();out=[]
    for k in range(0,len(chunks),batch):
        streams=[]
        for x in chunks[k:k+batch]:
            s=r.native.create_stream();s.accept_waveform(16000,x);streams.append(s)
        if batch==1:r.native.decode_stream(streams[0])
        else:r.native.decode_streams(streams)
        for s in streams:
            q=s.result
            out.append(dict(text=q.text,tokens=list(q.tokens),starts=list(q.timestamps),durations=list(q.durations),prob=list(q.ys_log_probs)))
    return time.monotonic()-start,out
decode(1)
if not hasattr(r.native,"decode_streams"):
    print("BATCH119 unavailable: native binding has no batch interface",flush=True);sys.exit(0)
old,a=decode(1)
for n in (2,3):
    try:
        new,b=decode(n)
        textual=all(x['text']==y['text'] and x['tokens']==y['tokens'] and x['starts']==y['starts'] and x['durations']==y['durations'] for x,y in zip(a,b))
        maxdiff=max((max((abs(x-y) for x,y in zip(p['prob'],q['prob'])),default=0) for p,q in zip(a,b)),default=0)
        print('BATCH119',json.dumps(dict(batch=n,serial=round(old,3),batch_seconds=round(new,3),exact=a==b,text_time_equal=textual,confidence_maxdiff=maxdiff)),flush=True)
    except (RuntimeError,ValueError,TypeError,MemoryError) as e:print('BATCH119 unavailable',n,type(e).__name__,str(e)[:300],flush=True)
