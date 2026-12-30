"""Paired native batched-inference experiment on public validation speech."""
import sys,os,time,json,wave,statistics
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent;APP=Path.cwd()
sys.path[:0]=[str(ROOT),str(APP/'engine'),str(APP),str(ROOT.parent/'prior/speech')]
from rapid_qa import ready
from fixtures import DIR,test_set
from rapid_backend import RapidModel,lexical
ready()
test_set('en_us',200,skip=57)
with wave.open(str(DIR/'en_us.wav'),'rb') as f:
    x=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype('f4')/32768
windows=[x[i:min(len(x),i+30*16000)] for i in range(0,len(x),25*16000) if len(x)-i>=6*16000]
def read(model,group,size):
    rows=[]
    for j in range(0,len(group),size):
        streams=[]
        for w in group[j:j+size]:
            s=model.native.create_stream()
            s.accept_waveform(16000,w)
            streams.append(s)
        if len(streams)==1:model.native.decode_stream(streams[0])
        else:model.native.decode_streams(streams)
        for s in streams:
            r=s.result
            rows.append((r.text,tuple(r.tokens),tuple(round(float(t),3) for t in r.timestamps),tuple(round(float(d),3) for d in r.durations)))
    return rows
def trial(model,size):
    start=time.monotonic();out=read(model,windows,size)
    return time.monotonic()-start,out
from inference import _available_bytes
if _available_bytes()<3*1024**3:raise RuntimeError('Not enough available memory for bounded batch benchmark')
m=RapidModel(APP/'models/rapid',4)
if not hasattr(m.native,'decode_streams'):
    print('RAPID_BATCH_UNSUPPORTED',flush=True);sys.exit(0)
# Warm up separately; do not count model load or input preparation.
read(m,[windows[0]],1)
baseline,ref=trial(m,1)
for size in [2,3,4,1]:
    if _available_bytes()<2*1024**3:break
    elapsed,out=trial(m,size)
    equal=sum(a==b for a,b in zip(ref,out))
    lexical_equal=sum(lexical(a[0])==lexical(b[0]) for a,b in zip(ref,out))
    print('RAPID_BATCH',json.dumps(dict(batch=size,baseline=round(baseline,3),seconds=round(elapsed,3),
        speedup=round(baseline/elapsed,3),exact=equal,lexical=lexical_equal,total=len(ref),remainingMemory=_available_bytes())),flush=True)
