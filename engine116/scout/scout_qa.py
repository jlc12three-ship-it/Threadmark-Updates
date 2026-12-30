"""Real local detector experiment (not production); measure added overlap evidence."""
from pathlib import Path
import json,sys,time,wave,os
import numpy as np
ROOT=Path(__file__).resolve().parents[2];APP=Path.cwd()
sys.path[:0]=[str(Path(__file__).resolve().parent),str(APP/'engine'),str(ROOT/'engine114'),str(ROOT/'prior/speech')]
from meeting_fixture import prepare
from model_cache import prepare as prepare_model
from audit_speech import detect_speech
from recording import detect_bounded
from speaker_turns import detector
import voice_runtime
from scout import discover,overlap,mask,DT
from scipy.optimize import linear_sum_assignment
from recluster_speakers import extract_embeddings,label_turns,cluster
from collections import Counter
from speaker_turns import exclusive_regions

def score(truth,pred):
    tp=int((truth&pred).sum());fp=int((~truth&pred).sum());fn=int((truth&~pred).sum())
    return dict(precision=round(tp/max(1,tp+fp),3),recall=round(tp/max(1,tp+fn),3),
        f1=round(2*tp/max(1,2*tp+fp+fn),3),tp=tp,fp=fp,fn=fn)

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

def evaluate(meeting):
    directory=APP.parent.parent/'samples'
    refs=prepare(meeting,directory,'balanced')
    with wave.open(str(directory/'meeting.wav'),'rb') as w:audio=np.frombuffer(w.readframes(w.getnframes()),dtype='<i2').astype('f4')/32768
    duration=len(audio)/16000;n=round(duration/DT)
    activity=detect_speech(audio,padding=0)
    cache=APP/'models';folder=prepare_model(cache,'base.en',0,lambda *_:None)['speakers']
    seg=folder/'segmentation.onnx';voice=str(folder/'embedding.onnx')
    with voice_runtime.session():
        turns=detect_bounded(audio,seg,voice,lambda *_:0)
        indices,vectors=extract_embeddings(audio,turns,voice)
        automatic=label_turns(turns,indices,vectors,None);forced=label_turns(turns,indices,vectors,4)
    raw=[(t['start'],t['end'],t['speaker']) for t in turns]
    local=detector(seg,voice,local=True)
    def view(origin,length):
        start=round(origin*16000);stop=start+length*16000
        first=max(0,start);last=min(len(audio),stop)
        clip=np.zeros(length*16000,dtype='f4');clip[first-start:last-start]=audio[first:last]
        rows=local.process(clip,lambda *_:0).sort_by_start_time()
        return [(origin+r.start,origin+r.end,int(r.speaker)) for r in rows]
    true=overlap([(a,b,c) for a,b,_,c in refs],n)
    began=time.monotonic();prior,new,sites=discover(raw,activity,duration,view)
    regions=exclusive_regions(turns,len(audio))
    counts=Counter(int(turns[int(i)]['speaker']) for i in indices)
    data=dict(meeting=meeting,seconds=round(time.monotonic()-began,2),native=attribution(turns,refs),
        auto=attribution(automatic,refs),knownFour=attribution(forced,refs),embeddingCounts=counts,
        exclusiveSeconds=round(sum(sum(b-a for a,b in spans) for spans in regions)/16000,2),
        sites=len(sites),baseline=score(true,prior),scout=score(true,prior|new),newFrames=int(new.sum()),newTrue=int((new&true).sum()))
    print('SCOUT',json.dumps(data),flush=True)
for meeting in ('ES2004a','ES2011a','ES2007a'):evaluate(meeting)
