"""Public meeting benchmarks for anonymous short-turn acoustic proposals."""
from pathlib import Path
import json,os,sys,wave,time
import numpy as np
ROOT=Path(__file__).resolve().parents[2];APP=Path.cwd()
sys.path[:0]=[str(ROOT/'engine114'),str(ROOT/'prior/speech'),str(APP/'engine'),str(APP),str(Path(__file__).parent)]
from meeting_fixture import prepare
from model_cache import prepare as models
from speaker_turns import exclusive_regions
from recording import detect_bounded
from recluster_speakers import extract_embeddings,label_turns
from speaker_count import choose
from refine_short_turns import embedding
from hybrid_voice import model_for
import voice_runtime
from scipy.optimize import linear_sum_assignment
from micro_anchors import inspect,bank_candidates

def score(rows,ref):
    names=sorted({t['speaker'] for t in rows if t['speaker'] is not None})
    who=sorted({t[3] for t in ref})
    matrix=np.zeros((len(who),len(names)),dtype=int)
    for a,b,_,speaker in ref:
        m=(a+b)/2
        live={t['speaker'] for t in rows if t['start']<=m<t['end']}
        if len(live)==1 and next(iter(live)) in names:matrix[who.index(speaker),names.index(next(iter(live)))]+=1
    i,j=linear_sum_assignment(matrix,maximize=True)
    return dict(speakers=len(names),correct=int(matrix[i,j].sum()),matched=int(matrix.sum()),reference=len(ref))
case=os.getenv('QA_CASE','hard')
meeting,kind={'easy':('ES2004a','balanced'),'hard':('ES2011a','balanced'),'third':('ES2007a','balanced'),'dominant':('ES2004a','dominant')}[case]
directory=APP.parent.parent/'samples'
ref=prepare(meeting,directory,kind)
with wave.open(str(directory/'meeting.wav'),'rb') as w:audio=np.frombuffer(w.readframes(w.getnframes()),dtype='<i2').astype('f4')/32768
folder=models(APP/'models','base.en',0,lambda *_:None)['speakers']
seg=folder/'segmentation.onnx';primary=str(folder/'embedding.onnx');secondary=str(model_for(APP/'models',None))
with voice_runtime.session():
    raw=detect_bounded(audio,seg,primary,lambda *_:0)
    indices,vectors=extract_embeddings(audio,raw,primary)
    count=choose(audio,raw,indices,vectors,primary)
    labels=label_turns(raw,indices,vectors,count['estimated'] if count else None)
    regions=exclusive_regions(raw,len(audio))
    probes=bank_candidates(raw,labels,regions)
    start=time.monotonic()
    p=voice_runtime.extractor(primary)
    # Separate witness built lazily within its own context.
    witness=[None]
    def secondary_probe(x):
        if witness[0] is None:witness[0]=voice_runtime.extractor(secondary)
        return embedding(witness[0],x)
    out,evidence=inspect(audio,raw,labels,indices,vectors,regions,lambda x:embedding(p,x),secondary_probe)
print('MICRO_ANCHORS_117',json.dumps(dict(case=case,elapsed=round(time.monotonic()-start,3),baseline=score(labels,ref),
    candidate=score(out,ref),count=count,evidence=evidence,bank_sizes=[len(banks) for _,banks in probes])),flush=True)
