"""Thread-count tuning screen for local native inference and voice detection."""
import os,sys,time,json,wave,gc
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
ROOT=Path(__file__).resolve().parent;APP=Path.cwd()
sys.path[:0]=[str(ROOT),str(APP/'engine'),str(APP),str(ROOT.parent/'prior/speech')]
from rapid_qa import ready
from fixtures import DIR,test_set
from rapid_backend import RapidModel
from recording import detect_bounded
from model_cache import installed
from measure import tokens
ready()
test_set('en_us',150,skip=72)
with wave.open(str(DIR/'en_us.wav'),'rb') as f:
    audio=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype('f4')/32768
voice=installed(APP/'models','speakers')
assert voice
windows=[audio[i:min(len(audio),i+20*16000)] for i in range(0,len(audio),17*16000) if len(audio)-i>=4*16000]
ref=None
def decode(model):
    rows=[]
    for x in windows:
        s=model.native.create_stream()
        s.accept_waveform(16000,x)
        model.native.decode_stream(s)
        r=s.result
        rows.append((tuple(tokens(r.text)),tuple(round(float(t),3) for t in r.timestamps),tuple(round(float(t),3) for t in r.durations)))
    return rows
for threads in (4,2,3,1):
    model=RapidModel(APP/'models/rapid',threads)
    first=model.native.create_stream();first.accept_waveform(16000,windows[0]);model.native.decode_stream(first)
    start=time.monotonic();result=decode(model);raw=time.monotonic()-start
    if ref is None:ref=result
    started=time.monotonic()
    with ThreadPoolExecutor(1) as pool:
        future=pool.submit(detect_bounded,audio,voice/'segmentation.onnx',str(voice/'embedding.onnx'),lambda *_:0)
        both=decode(model)
        after=time.monotonic()
        regions=future.result()
    total=time.monotonic()-started
    print('RAPID_THREADS',json.dumps(dict(threads=threads,rawSeconds=round(raw,2),combinedSeconds=round(total,2),
        decodeInParallel=round(after-started,2),voiceWait=round(total-(after-started),2),
        exact=sum(a==b for a,b in zip(ref,both)),lexical=sum(a[0]==b[0] for a,b in zip(ref,both)),windows=len(ref),turns=len(regions))),flush=True)
    del model,first;gc.collect()
