"""Known-source simultaneous/interruption fixtures, references disjoint from query."""
from pathlib import Path
import os,sys,json,time
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/'engine119'),str(ROOT/'engine118'),str(ROOT/'engine114'),str(ROOT/'prior/speech'),str(APP/'engine'),str(APP)]
import numpy as np
from ownership import build_bank, read_words, evidence
from ownership_adaptive import identify_adaptive as identify
# Load only pinned public fixture helpers, not the previous benchmark loop.
code=(ROOT/'engine118/deep_trial.py').read_text().split("cache=APP/'models'\nskip=")[0]
exec(code)
from overlap_review import _guarded_refine
from model_cache import prepare
from faster_whisper import WhisperModel
from speech_language import configure
cache=APP/'models';configure('en','base.en')
case=os.environ['QA_CASE'];split,skip=case.split('-');skip=int(skip)
if split=='test':
    code=code.replace("'dev.tsv'","'test.tsv'").replace("'audio/dev.tar.gz'","'audio/test.tar.gz'")
    exec(code)
v=pair(skip,cache)
folder=prepare(cache,'deep-separator',1,lambda *_:None)['deep-separator']
speaker=prepare(cache,'base.en',0,lambda *_:None)
model=load(folder/'mossformer2_ss_16k.onnx')
asr=WhisperModel(str(speaker['base.en']),device='cpu',compute_type='int8',cpu_threads=2,local_files_only=True)
anchors={name:[x[:28800],x[28800:57600]] for name,x in enumerate(v)}
extractors=[voice_runtime.extractor(speaker['speakers']/'embedding.onnx'),voice_runtime.extractor(model_for(cache,None))]
bank=build_bank(extractors,anchors)
n=round(6.4*16000)
def si(ref,x):
    ref=ref-np.mean(ref);x=x-np.mean(x)
    scale=np.dot(ref,x)/max(1e-8,np.dot(ref,ref));s=ref*scale;err=x-s
    return float(10*np.log10(max(1e-9,np.dot(s,s))/max(1e-9,np.dot(err,err))))
for kind in ['simultaneous','interruption','solo']:
    q=np.stack([x[57600:57600+n].copy() for x in v]);assert q.shape==(2,n)
    if kind=='interruption':q[1,:32000]=0;q[1,62400:]=0
    if kind=='solo':q[1,:]=0
    else:q[1]*=.65*max(1e-7,np.std(q[0]))/max(1e-7,np.std(q[1]))
    q*=.8/max(.001,np.max(np.abs(q.sum(0))));audio=q.sum(0)
    raw=separate(model,audio)
    start=time.monotonic()
    try:
        estimates,spans=tracks(audio,raw);req=dict(cache=cache,language='en',enhancement='deep-separate')
        hints=voice_hints(req,estimates,spans)
        estimates,spans,hints=_guarded_refine(req,audio,raw,estimates,spans,hints)
        labels=identify(extractors,bank,estimates,spans)
        matrix=np.array([[si(q[i],t) for i in range(2)] for t in estimates])
        truth=[0,1] if matrix[0,0]+matrix[1,1]>matrix[0,1]+matrix[1,0] else [1,0]
        correct=labels==truth if all(i is not None for i in labels) else None
        merged=read_words(audio,detect_speech(audio,padding=0),asr)
        reads=[read_words(x,sp,asr) for x,sp in zip(estimates,spans)]
        # Score ownership only when the clean source decoder independently
        # recognizes the same timed word on exactly one clean source. This
        # is a proxy evaluation, not human-reference word accuracy.
        refreads=[read_words(x,detect_speech(x,padding=0),asr) if np.std(x)>1e-6 else [] for x in q]
        proposed=confirmed=wrong=unknown=0
        for w in merged:
            name=evidence(w,reads,labels)
            if name is None:continue
            proposed+=1;expected=evidence(w,refreads,[0,1])
            if expected is None:unknown+=1
            elif expected==name:confirmed+=1
            else:wrong+=1
        item=dict(case=case,kind=kind,bank=bank is not None,gate=True,labels=labels,truth=truth,correct=correct,
                  proposals=proposed,confirmed=confirmed,wrong=wrong,unknown=unknown,
                  elapsed=round(time.monotonic()-start,3))
    except ReviewError:
        item=dict(case=case,kind=kind,bank=bank is not None,gate=False,labels=[None,None],correct=None,proposals=0,confirmed=0,wrong=0,unknown=0)
    print('OWNER119',json.dumps(item),flush=True)
    assert kind!='solo' or item['labels']==[None,None]
    assert item['correct'] is not False and item['wrong']==0
