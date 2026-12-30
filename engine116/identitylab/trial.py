"""Evaluate acoustic co-occurrence constraints on public meeting QA sets."""
from pathlib import Path
import json,sys,time,wave
import numpy as np
ROOT=Path(__file__).resolve().parents[2];APP=Path.cwd()
sys.path[:0]=[str(Path(__file__).parent),str(APP/'engine'),str(ROOT/'engine114'),str(ROOT/'prior/speech'),str(ROOT/'engine116')]
from overlay116 import apply
apply(APP,ROOT/'engine116/changes.json')
from meeting_fixture import prepare
from model_cache import prepare as prepare_model
from recording import detect_bounded
import voice_runtime
from scipy.optimize import linear_sum_assignment
from recluster_speakers import extract_embeddings,label_turns
from constraints import resolve

def attribution(rows,reference):
    names=sorted({r['speaker'] for r in rows if r['speaker'] is not None})
    truth=sorted({x[3] for x in reference})
    v=np.zeros((len(truth),len(names)),dtype=int)
    for a,b,_,who in reference:
        t=(a+b)/2
        active={r['speaker'] for r in rows if r['start']<=t<r['end']}
        if len(active)==1 and next(iter(active)) in names:v[truth.index(who),names.index(next(iter(active)))]+=1
    i,j=linear_sum_assignment(v,maximize=True)
    return dict(labels=len(names),correct=int(v[i,j].sum()),matched=int(v.sum()),reference=len(reference))
for meeting in ('ES2004a','ES2011a','ES2007a'):
    directory=APP.parent.parent/'samples'
    refs=prepare(meeting,directory,'balanced')
    with wave.open(str(directory/'meeting.wav'),'rb') as w:audio=np.frombuffer(w.readframes(w.getnframes()),dtype='<i2').astype('f4')/32768
    folder=prepare_model(APP/'models','base.en',0,lambda *_:None)['speakers']
    seg=folder/'segmentation.onnx';voice=str(folder/'embedding.onnx')
    with voice_runtime.session():
        turns=detect_bounded(audio,seg,voice,lambda *_:0)
        indices,vectors=extract_embeddings(audio,turns,voice)
        labels=label_turns(turns,indices,vectors,None)
    start=time.monotonic()
    out,evidence=resolve(turns,labels,indices,vectors)
    print('ACOUSTIC_CONSTRAINTS',json.dumps(dict(meeting=meeting,evidence=evidence,baseline=attribution(labels,refs),
          candidate=attribution(out,refs),seconds=round(time.monotonic()-start,4))),flush=True)
