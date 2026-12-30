"""Compare fewer static source separation tiles, keeping voice ordering gates."""
import sys,os,time,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent;APP=Path.cwd()
sys.path[:0]=[str(ROOT),str(APP/'engine'),str(APP),str(ROOT.parent/'prior/speech')]
from deep_fixtures import pair,mix,quality
from model_cache import prepare
from deep_separator import load,separate
from overlap_review import tracks,voice_hints,ReviewError
import voice_runtime
import importlib.util
spec=importlib.util.spec_from_file_location("exact_overlay",ROOT/"overlay.py")
ov=importlib.util.module_from_spec(spec);spec.loader.exec_module(ov)
# Directly check the combined candidate and exact original source.
p=APP/'engine/deep_separator.py'
saved=p.read_bytes()
ov.apply(APP,ROOT/'deep-stride-changes.json')
# module was imported before applying; reload under a new name.
spec=importlib.util.spec_from_file_location("sparse_separator",p)
new=importlib.util.module_from_spec(spec);spec.loader.exec_module(new)
cache=APP/'models'
folder=prepare(cache,'deep-separator',1,lambda *_:None)['deep-separator']
model=load(folder/'mossformer2_ss_16k.onnx')
group=os.getenv('QA_CASE','it')
try:
    voices=pair({'it':'it_it','sk':'sk_sk','en':'en_us'}[group],skip=14)
    for ratio,offset,short,length in [(.75,1.2,False,7.),(.3,2.,True,6.8),(.65,2.,False,8.)]:
        mixture,ref=mix(voices,ratio,offset,short)
        mixture=mixture[:round(length*16000)];ref=ref[:,:len(mixture)]
        result=[]
        for sparse in (False,True):
            start=time.monotonic()
            try:
                raw=new.separate(model,mixture,sparse=sparse)
                elapsed=time.monotonic()-start
                with voice_runtime.session():
                    signals,spans=tracks(mixture,raw);voice_hints({'cache':cache},signals,spans)
                values=quality(ref,signals)
                result.append(dict(sparse=sparse,accepted=True,seconds=round(elapsed,2),si=[round(float(v),2) for v in values]))
            except (ValueError,ReviewError) as exc:
                result.append(dict(sparse=sparse,accepted=False,seconds=round(time.monotonic()-start,2)))
        print('DEEP_STRIDE',json.dumps(dict(locale=group,ratio=ratio,length=length,results=result)),flush=True)
finally:p.write_bytes(saved)
