import sys,types,os
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace as NS
import numpy as np
APP=Path.cwd();sys.path[:0]=[str(APP/'engine'),str(APP)]
try:import faster_whisper
except ImportError:
    obj=types.ModuleType('faster_whisper');obj.WhisperModel=object;sys.modules['faster_whisper']=obj
from transcription_overlap import pause_plan
from stage_clock import DecoderClock
from rapid_backend import RapidModel
RATE=16000
# The precise quiet midpoint is the only unoverlapped cut.
x=np.ones(40*RATE,dtype='f4')*.03
spans=[(0,8),(9,18),(19,27),(28,39)]
for (_,b),(c,_) in zip(spans,spans[1:]):x[round(b*RATE):round(c*RATE)]=0
with patch.dict(os.environ,THREADMARK_LANGUAGE='sk'):
    plan=pause_plan(x,0,40,spans,spans)
    assert plan and plan[0][0]==0 and plan[-1][1]==40
    prev=None
    for a,b,_ in plan:
        if prev is not None:
            assert a<=prev
            if a==prev:assert np.max(np.abs(x[round((a-.15)*RATE):round((a+.15)*RATE)]))==0
        prev=b
    assert list(DecoderClock(0,40,spans,native=True,activity=spans,schedule=plan).remaining)==plan
    # The detector reports pauses, but actual PCM is not quiet. Refuse all
    # non-overlapping cuts rather than trust the detector alone.
    assert pause_plan(np.full_like(x,.03),0,40,spans,spans) is None
    # The native adapter must preserve lexical spaces at independent cuts.
    r=NS(tokens=['▁word'],timestamps=[.1],durations=[.2],ys_log_probs=[-.1],text='word')
    m=object.__new__(RapidModel);m.native_windows=0
    stream=NS(accept_waveform=lambda *_:None,result=r)
    m.native=NS(create_stream=lambda:stream,decode_stream=lambda _:None)
    rows=m._read(np.zeros(RATE,dtype='f4'))
    assert rows[0]['text']==' word'
print('PASS quiet-cut waveform gate, monotonic coverage and exact lexical spacing')
