"""Regression tests for guarded Turbo work avoidance and safe fallback."""
from pathlib import Path
from types import SimpleNamespace as NS
import sys, os, tempfile
from unittest.mock import patch
from threading import Event
import numpy as np
sys.path[:0]=[str(Path.cwd()/'engine'),str(Path.cwd())]
import transcription_overlap as t, inference as inf, model_cache
def word(token,start,end,prob=.98):
    return dict(text=token,start=start,end=end,probability=prob)
tail=[word("come",28.4,28.8),word("here",28.8,29.3)]
after=tail+[word("now",29.4,30.1)]
assert t._same_boundary(tail,after,29.3,30)
for mismatch in [tail, after[:1], [dict(after[0],text="go"),*after[1:]],
                 [*tail,dict(after[2],probability=.19)], [*tail,dict(after[2],start=29.9)],
                 [*tail,dict(after[2],check_text=True)], [*tail,*tail,after[2]]]:
    assert not t._same_boundary(tail,mismatch,29.3,30),mismatch
model=NS(model=NS(device='cpu'),aligned_end=29.3,confirmed_joins=0)
def segment(rows):
    return NS(words=[NS(word=w['text'],start=w['start'],end=w['end'],probability=w['probability']) for w in rows])
def items():
    yield segment(tail)
    raise AssertionError("Unnecessary decoder pass")
assert len(list(t._confirmed_retry(items(),model,0,30,lambda:after)))==1
assert model.confirmed_joins==1
reply=segment([word('no',29.4,29.8)])
for unlikely in ([],tail):
    full=list(t._confirmed_retry(iter([segment(tail),reply]),model,0,30,lambda:unlikely))
    assert len(full)==2 and full[-1] is reply
model.aligned_end=29.8
assert len(list(t._confirmed_retry(iter([segment(tail),reply]),model,0,30,lambda:after)))==2
print("PASS agreement, disagreement, short reply, timing, ambiguity, low probability, unfinished native pass")

data=np.zeros(80*16000,dtype=np.float32)
calls=[]
def decode(audio,m,start,stop,inside,hotwords,side,**kw):
    calls.append((start,'preview' in kw))
    if 'preview' in kw:
        assert kw['preview']() is kw['preview']()
    return [word('ok',start+6,start+6.5)],[]
with patch.object(t,'decode_chunk',side_effect=decode):
    outputs=list(t.decode_windows(data,model,0,80,[(0,80)]))
    assert calls==[(0,True),(25,False),(50,False)] and len(outputs)==3
    assert sum(len(w['words']) for w in outputs)==3
    calls.clear()
    list(t.decode_windows(data,model,0,80,[(0,80)],side=0))
    assert calls==[(0,False),(25,False),(50,False)]
    calls.clear()
    list(t.decode_windows(data,model,0,30,[(0,30)]))
    assert calls==[(0,False)]
    calls.clear()
    list(t.decode_windows(data,model,0,80,[(0,15)]))
    assert calls==[(0,False)]
print("PASS bounded lookahead, single consumption, last window, stereo and silence")

with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ,THREADMARK_CHECKPOINT_DIR=folder), \
        patch.object(t,'read_words',return_value=[]) as read, \
        patch.object(t,'check_window',return_value=([],[])):
    args=(data,model,0,30,[(0,80)],'','mix')
    kw=dict(preview=lambda:[],next_window=(25,55,[(0,80)]))
    t.decode_chunk(*args,**kw)
    t.decode_chunk(*args,**kw)
    assert read.call_count==1
    data[43*16000]=.01
    t.decode_chunk(*args,**kw)
    assert read.call_count==2
    t.decode_chunk(*args)
    assert read.call_count==3
    data[6*16000]=.2
    t.decode_chunk(*args)
    assert read.call_count==4
print("PASS checkpoints bound to both inputs and non-preview independence")
args=NS(model="turbo",models=Path('models'))
signal=Event()
finished=Event()
def verify(root,name):
    signal.set()
    assert finished.wait(8)
    return 'ok'
def detect(x):
    assert signal.wait(8)
    finished.set()
    return [(0,5)]
with patch.object(inf,'_logical_cpus',return_value=4),patch.object(inf,'_available_bytes',return_value=4*1024**3),patch.dict(os.environ, THREADMARK_CPU_MODE='balanced'):
    with patch.object(model_cache,'installed',side_effect=verify):
        assert inf.detect_and_check(data,args,detect)==([(0,5)],'ok')
    with patch.object(model_cache,'installed',side_effect=OSError):
        assert inf.detect_and_check(data,args,lambda x:[])==([],None)
    with patch.object(model_cache,'installed',side_effect=AssertionError('unexpected parallel work')):
        assert inf.detect_and_check(data[:100],args,lambda x:[])==([],None)
        with patch.dict(os.environ,THREADMARK_CPU_MODE='quiet'):
            assert inf.detect_and_check(data,args,lambda x:[])==([],None)
print("PASS concurrent model verification, I/O recovery and quiet/short fallback")
