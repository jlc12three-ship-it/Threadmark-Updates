"""Synthetic validation for optional native window policy; no audio assets."""
import os,sys,types
from pathlib import Path
from unittest.mock import patch
import numpy as np
APP=Path.cwd();sys.path[:0]=[str(APP/'engine'),str(APP)]
from rapid_backend import aligned,AlignmentError
try:import faster_whisper
except ImportError:
    stub=types.ModuleType("faster_whisper");stub.WhisperModel=object;sys.modules["faster_whisper"]=stub
from transcription_overlap import rapid_plan,window_plan
from stage_clock import DecoderClock
from types import SimpleNamespace as NS

def rows(length,lang,activity,speech):
    with patch.dict(os.environ,THREADMARK_LANGUAGE=lang):
        sequence=list(rapid_plan(0,length,speech,activity))
        clock=DecoderClock(0,length,speech,native=True,activity=activity)
        assert sequence==list(clock.remaining)
    assert sequence[0][0]==0 and sequence[-1][1]==length
    assert all(0<=a<b<=length and b-a<=30 for a,b,_ in sequence)
    assert all(x[0]<y[0]<x[1] and x[1]<y[1] for x,y in zip(sequence,sequence[1:]))
    return [(a,b) for a,b,_ in sequence]
for length in [.2,5.,17.9,18.,18.01,20.,20.1,24.3,31.,60.,207.5,1206.42]:
    activity=[(a,min(a+2,length)) for a in range(0,int(length),4) if a<length]
    for lang in ('en','pt','sk','it','de'):
        plan=rows(length,lang,activity,activity)
        if lang not in ('en','pt','sk'):
            assert plan==[(a,b) for a,b,_ in window_plan(0,length,activity)]
# Every word maintains source lexical tokens; long duration can be clamped
# only with independently supplied silence evidence and quiet trailing PCM.
fixture=NS(tokens=['▁word'],timestamps=[.1],durations=[3.8],ys_log_probs=[-.1],text='word')
samples=np.zeros(4*16000,dtype='f4');samples[1600:6400]=.05
stub=types.ModuleType("audit_speech");stub.detect_speech=lambda *_a,**_k:[(.08,.38)]
with patch.dict(sys.modules,{'audit_speech':stub}):
    words=aligned(fixture,4.,samples)
    assert words[0]['text']=='word' and .3<words[0]['end']<.6
    blocked=samples.copy();blocked[10000:11000]=.05
    for item,spans in [(blocked,[(.08,.38)]),(samples,[(.08,.38),(1.0,1.4)])]:
        stub.detect_speech=lambda *_a,**_k:spans
        try:aligned(fixture,4.,item)
        except AlignmentError:pass
        else:raise AssertionError('Non-quiet long duration was accepted')
print('PASS exact native schedule coverage/ETA, legacy Whisper schedule, bounded silence-only timing repair')
