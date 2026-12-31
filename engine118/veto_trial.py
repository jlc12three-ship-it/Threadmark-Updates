"""Test independent reference pairs plus actual same-reader controls."""
from pathlib import Path
import os,sys,json,time
import numpy as np
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/'engine118'),str(ROOT/'prior/speech'),str(APP/'engine'),str(APP)]
source=(ROOT/'engine118/deep_trial.py').read_text().split("cache=APP/'models'\nskip=")[0]
# Dev first two pairs are exact previous fixtures. Use the separate test
# split for holdouts to avoid exhausting the short dev corpus.
case=os.environ['QA_CASE']
skip=int(case.split('-')[1]);split=case.split('-')[0]
if split=='test':
    source=source.replace("'dev.tsv'","'test.tsv'").replace("'audio/dev.tar.gz'","'audio/test.tar.gz'")
exec(source)
from voice_veto import probe
cache=APP/'models';v=pair(skip,cache)
folder=prepare(cache,'deep-separator',1,lambda *_:None)['deep-separator']
speakers=prepare(cache,'base.en',0,lambda *_:None)['speakers']
model=load(folder/'mossformer2_ss_16k.onnx')
def verify(x,raw):
    try:
        with voice_runtime.session():
            st,sp=tracks(x,raw)
            ex=[voice_runtime.extractor(str(speakers/'embedding.onnx')),voice_runtime.extractor(str(model_for(cache,None)))]
            info=probe(x,st,sp,ex)
            try:voice_hints({'cache':cache},st,sp);ok=True
            except ReviewError:ok=False
        return ok,info,st
    except ReviewError:return False,None,raw
for seconds,db,delay in [(6.8,0,.25),(9.5,-8,.35)]:
    x,ref=mix(v,seconds,db,delay)
    try:raw=separate(model,x)
    except ValueError:
        print('VETO118',json.dumps(dict(case=case,seconds=seconds,kind='pair',baseline=False,continuity=False)),flush=True);continue
    a,p,s=verify(x,raw);b,q,t=verify(x,refine(x,raw))
    print('VETO118',json.dumps(dict(case=case,seconds=seconds,db=db,kind='pair',baseline=a,candidate=b,proof=p,new_proof=q,old=scores(ref,s),new=scores(ref,t))),flush=True)
for i,solo in enumerate(v):
    x=solo[:int((6.8 if i==0 else 9.5)*16000)]
    try:raw=separate(model,x)
    except ValueError:
        print('VETO118',json.dumps(dict(case=case,reader=i,kind='solo',baseline=False,continuity=False)),flush=True);continue
    a,p,s=verify(x,raw);b,q,t=verify(x,refine(x,raw))
    print('VETO118',json.dumps(dict(case=case,reader=i,kind='solo',baseline=a,candidate=b,proof=p,new_proof=q)),flush=True)
