"""Independent English acoustic-only comparison; labels from reference only score."""
from pathlib import Path
import os,sys,wave,json,time
import numpy as np
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/'engine118'),str(APP/'engine'),str(APP)]
from meeting_fast import prepare
from model_cache import prepare as models
from speaker_turns import exclusive_regions
from recording import detect_bounded
from recluster_speakers import extract_embeddings,label_turns
from speaker_count import choose
from refine_short_turns import embedding
from hybrid_voice import model_for
from audit_speech import detect_speech
import voice_runtime
from scipy.optimize import linear_sum_assignment
from prototype_lab import clean_tiles,project
from shortlearn import fit,query_sites,infer

def score(rows,ref):
    names=sorted({t['speaker'] for t in rows if t['speaker'] is not None});who=sorted({t[3] for t in ref})
    matrix=np.zeros((len(who),len(names)),dtype=int)
    for a,b,_,speaker in ref:
        m=(a+b)/2;live={t['speaker'] for t in rows if t['start']<=m<t['end']}
        if len(live)==1 and next(iter(live)) in names:matrix[who.index(speaker),names.index(next(iter(live)))]+=1
    i,j=linear_sum_assignment(matrix,maximize=True)
    return dict(speakers=len(names),correct=int(matrix[i,j].sum()),matched=int(matrix.sum()),reference=len(ref),accuracy=round(100*matrix[i,j].sum()/max(1,matrix.sum()),2))
case=os.environ['QA_CASE']
meeting,kind={'easy':('ES2004a','balanced'),'hard':('ES2011a','balanced'),'third':('ES2007a','balanced'),'dominant':('ES2004a','dominant'),'holdout':('ES2008a','balanced')}[case]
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
    start=time.monotonic()
    sites=clean_tiles(raw,regions,len(audio),detect_speech(audio,padding=0))
    def extract(path):
        e=voice_runtime.extractor(path)
        return [embedding(e,audio[l:r]) for _,_,_,l,r in sites]
    a,b=extract(primary),extract(secondary)
    valid=[i for i,(x,y) in enumerate(zip(a,b)) if x is not None and y is not None and np.isfinite(x).all() and np.isfinite(y).all()]
    a,b=np.asarray([a[i] for i in valid]),np.asarray([b[i] for i in valid]);sites=[sites[i] for i in valid]
    bank=fit(a,b,labels,sites)
    queries=query_sites(raw,labels,regions,detect_speech(audio,padding=0),bank,sites)
    proposal=[]
    for mod in [primary,secondary]:
        e=voice_runtime.extractor(mod)
        result=[embedding(e,audio[l:r]) for _,_,_,l,r,_ in queries]
        if mod==primary:one=result
        else:two=result
    for (left,right,i,_,_,fragment),x,y in zip(queries,one,two):
        if x is None or y is None:continue
        who=infer(a,b,bank,sites,left,right,x,y,labels[i]['speaker'],fragment)
        if who is not None:proposal.append((left,right,i,who))
    candidate=project(labels,proposal)
    evidence=dict(bank=[dict(name=z['name'],anchors=len(z['ids']),vote=z['vote']) for z in bank],queries=len(queries),
        proposals=len(proposal),covered=round(sum(b-a for a,b,_,_ in proposal),2))

print('SHORT118',json.dumps(dict(case=case,elapsed=round(time.monotonic()-start,3),tiles=len(sites),baseline=score(labels,ref),candidate=score(candidate,ref),evidence=evidence)),flush=True)
