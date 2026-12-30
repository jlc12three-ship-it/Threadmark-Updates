"""Test actual optional separator, compare dense vs auto and enforce voice gates."""
import sys,time,json,os
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent.parent;APP=Path.cwd()
sys.path[:0]=[str(APP/'engine'),str(ROOT/'engine114'),str(ROOT/'prior/speech')]
from deep_fixtures import pair,mix,quality
from deep_separator import load,separate
from model_cache import prepare
from overlap_review import tracks,voice_hints,deep_sources,ReviewError
import voice_runtime
cache=APP/'models'
folder=prepare(cache,'deep-separator',1,lambda *_:None)['deep-separator']
model=load(folder/'mossformer2_ss_16k.onnx')
for locale in ('it_it','sk_sk'):
    voices=pair(locale,skip=22)
    x,ref=mix(voices,.3,2.,True);x=x[:round(6.8*16000)];ref=ref[:,:len(x)]
    summary=[]
    for sparse in (False,None):
        t=time.monotonic();raw=separate(model,x,sparse=sparse);wall=time.monotonic()-t
        with voice_runtime.session():
            signals,spans=tracks(x,raw);voice_hints({'cache':cache},signals,spans)
        score=quality(ref,signals)
        summary.append(dict(sparse=sparse,time=round(wall,3),si=[round(float(v),3) for v in score]))
    print('DEEP_116',json.dumps(dict(locale=locale,results=summary)),flush=True)
    assert all(b>=a-1 for a,b in zip(summary[0]['si'],summary[1]['si']))
    assert summary[1]['time']<=summary[0]['time']*1.10
    # Same public reader alone: never create two confidently distinct voices.
    solo=ref[0]
    try:
        out=separate(model,solo)
        with voice_runtime.session():
            signals,spans=tracks(solo,out);voice_hints({'cache':cache},signals,spans)
    except (ValueError,ReviewError):pass
    else:raise AssertionError('False two-voice separation accepted')
    if locale=='it_it':
        wall=time.monotonic();out=deep_sources({'cache':cache},x)
        with voice_runtime.session():
            signals,spans=tracks(x,out);voice_hints({'cache':cache},signals,spans)
        assert out.shape==(2,len(x))
        q=quality(ref,signals)
        print('DEEP_116_API',json.dumps(dict(seconds=round(time.monotonic()-wall,2),si=[round(float(v),3) for v in q])),flush=True)
        assert all(float(b)>=a-1 for a,b in zip(summary[0]['si'],q))
