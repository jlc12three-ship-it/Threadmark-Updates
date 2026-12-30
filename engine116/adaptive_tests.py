"""Unit gates for candidate scheduling, resource limits and sparse recovery."""
import sys,os,types
from pathlib import Path
from unittest.mock import patch
import numpy as np
APP=Path.cwd()
sys.path[:0]=[str(APP/'engine'),str(APP)]
try:import faster_whisper
except ImportError:
    stub=types.ModuleType('faster_whisper');stub.WhisperModel=object;sys.modules['faster_whisper']=stub
from inference import thread_budget
from transcription_overlap import pause_plan
from stage_clock import DecoderClock
import deep_separator as deep
R=16000
with patch('inference._logical_cpus',return_value=4),patch.dict(os.environ,THREADMARK_CPU_MODE='balanced',THREADMARK_LANGUAGE='en'):
    assert thread_budget('rapid')==2 and thread_budget('turbo')==4
with patch('inference._logical_cpus',return_value=4),patch.dict(os.environ,THREADMARK_CPU_MODE='wide'):assert thread_budget('rapid')==4
with patch('inference._logical_cpus',return_value=4),patch.dict(os.environ,THREADMARK_CPU_MODE='quiet'):assert thread_budget('rapid')==1
with patch('inference._logical_cpus',return_value=24),patch.dict(os.environ,THREADMARK_CPU_MODE='balanced'):assert thread_budget('rapid')==8
for lang,dur in [('en',310),('sk',40)]:
    x=np.ones(dur*R,dtype='f4')*.035
    spans=[(a,min(a+8,dur)) for a in range(0,dur,10)]
    for (_,b),(c,_) in zip(spans,spans[1:]):x[round(b*R):round(c*R)]=0.
    with patch.dict(os.environ,THREADMARK_LANGUAGE=lang):
        plan=pause_plan(x,0,dur,spans,spans)
        assert plan and plan[0][0]==0 and plan[-1][1]==dur
        assert list(DecoderClock(0,dur,spans,native=True,activity=spans,schedule=plan).remaining)==plan
        for (a,b,_),(c,d,_) in zip(plan,plan[1:]):
            assert a<c<=b<d and b-a<=24
            if abs(c-b)<1e-6:assert np.max(np.abs(x[round((c-.15)*R):round((c+.15)*R)]))==0
        assert pause_plan(np.ones_like(x)*.035,0,dur,spans,spans) is None
with patch('inference._logical_cpus',return_value=4),patch.dict(os.environ,THREADMARK_CPU_MODE='balanced',THREADMARK_LANGUAGE='pt'):
    assert thread_budget('rapid')==4
    assert pause_plan(np.zeros(40*R,dtype='f4'),0,40,[(0,8),(10,18)],[(0,8),(10,18)]) is None
with patch.dict(os.environ,THREADMARK_LANGUAGE='en'):
    assert pause_plan(np.zeros(40*R,dtype='f4'),0,40,[(0,8),(10,18)],[(0,8),(10,18)]) is None
for n in range(R,12*R+1,127):
    dense=deep.tile_points(n);sparse=deep.tile_points(n,sparse=True)
    assert dense[0]==sparse[0]==0
    if n>deep.WIDTH:
        for pts in (dense,sparse):
            assert pts[-1]==n-deep.WIDTH
            assert all(0<b-a<=51200 for a,b in zip(pts,pts[1:]))
        assert len(sparse)<=len(dense)
x=np.zeros(round(6.8*R),dtype='f4')
with patch.object(deep,'_separate',side_effect=[ValueError('continuity'),np.zeros((2,len(x)),dtype='f4')]) as mock:
    assert deep.separate(object(),x).shape==(2,len(x))
    assert [c.args[2] for c in mock.call_args_list]==[True,False]
with patch.object(deep,'_separate',return_value=np.zeros((2,8*R),dtype='f4')) as mock:
    deep.separate(object(),np.zeros(8*R,dtype='f4'))
    assert mock.call_args.args[2] is False
print('PASS resource budgets, English long-run quiet-cut/false-cut gates, coverage, exact timer, sparse/deep fallback')
