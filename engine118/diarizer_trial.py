"""Compare independently trained localization models and native clustering.
References used exclusively for scoring, not policy or selecting output.
"""
from pathlib import Path
import os,sys,wave,json,time
import numpy as np
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/'engine118'),str(APP/'engine'),str(APP)]
from meeting_fast import prepare
from model_cache import prepare as models
from recording import detect_bounded
from recluster_speakers import extract_embeddings,label_turns,means
from speaker_count import choose
from hybrid_voice import model_for
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import silhouette_score
from speaker_turns import exclusive_regions
import speaker_turns,voice_runtime
from unittest.mock import patch

def score(rows,ref):
    names=sorted({t['speaker'] for t in rows if t['speaker'] is not None});who=sorted({t[3] for t in ref})
    matrix=np.zeros((len(who),len(names)),dtype=int)
    for a,b,_,speaker in ref:
        m=(a+b)/2;live={t['speaker'] for t in rows if t['start']<=m<t['end']}
        if len(live)==1 and next(iter(live)) in names:matrix[who.index(speaker),names.index(next(iter(live)))]+=1
    i,j=linear_sum_assignment(matrix,maximize=True)
    return dict(speakers=len(names),correct=int(matrix[i,j].sum()),matched=int(matrix.sum()),reference=len(ref),
        accuracy=round(100*matrix[i,j].sum()/max(1,matrix.sum()),2))
def objective(raw,labels,j,v,regions):
    ids=[k for k,i in enumerate(j) if labels[i]['speaker'] is not None];groups=np.asarray([labels[j[k]]['speaker'] for k in ids])
    if len(set(groups))<2 or len(ids)<=len(set(groups)):return None
    vec=v[ids];k=len(set(groups));c=means(vec,groups);counts=np.unique(groups,return_counts=True)[1]
    quality=float(silhouette_score(vec,groups,metric='cosine'))
    coherent=0;all_duration=0;known_duration=0
    for i,reg in enumerate(regions):
        d=sum(b-a for a,b in reg)/16000
        all_duration+=d
        if labels[i]['speaker'] is not None:known_duration+=d
    for k0,g in enumerate(groups):
        peers=np.flatnonzero((groups==g)&(np.arange(len(groups))!=k0))
        if not len(peers):continue
        p=vec[peers].mean(0);p/=max(1e-8,np.linalg.norm(p))
        rival=max((float(x@vec[k0]) for gg,x in zip(sorted(set(groups)),c) if gg!=g),default=0)
        if float(vec[k0]@p)>=.4 and float(vec[k0]@p)-rival>=.12:coherent+=1
    return dict(silhouette=round(quality,3),counts=counts.tolist(),coherent=coherent,observations=len(ids),
                coverage=round(known_duration/max(.001,all_duration),3),rival=round(float(np.max(c@c.T-np.eye(k))),3),native=len({r['speaker'] for r in raw}))

case=os.environ['QA_CASE']
meeting,kind={'easy':('ES2004a','balanced'),'hard':('ES2011a','balanced'),'third':('ES2007a','balanced'),'dominant':('ES2004a','dominant'),'holdout':('ES2008a','balanced')}[case]
directory=APP.parent.parent/'samples';ref=prepare(meeting,directory,kind)
with wave.open(str(directory/'meeting.wav'),'rb') as w:audio=np.frombuffer(w.readframes(w.getnframes()),dtype='<i2').astype('f4')/32768
folder=models(APP/'models','base.en',0,lambda *_:None)['speakers']
seg=folder/'segmentation.onnx';primary=str(folder/'embedding.onnx');secondary=str(model_for(APP/'models',None))
for name,model,threshold in [('baseline',primary,.50),('resnet40',primary,.40),('resnet60',primary,.60),('cam50',secondary,.50)]:
    # Use new model session for each threshold. Independent primary
    # embeddings score labels even when the localizer uses CAM++.
    orig=speaker_turns.sherpa_onnx.FastClusteringConfig
    def config(*a,**k):
        return orig(*a,**{**k,'threshold':threshold})
    start=time.monotonic()
    with patch.object(speaker_turns.sherpa_onnx,'FastClusteringConfig',side_effect=config):
        with voice_runtime.session():
            raw=detect_bounded(audio,seg,model,lambda *_:0)
            indices,vectors=extract_embeddings(audio,raw,primary)
            count=choose(audio,raw,indices,vectors,primary)
            labels=label_turns(raw,indices,vectors,count['estimated'] if count else None)
            measure=objective(raw,labels,indices,vectors,exclusive_regions(raw,len(audio)))
    print('DIARIZER118',json.dumps(dict(case=case,method=name,elapsed=round(time.monotonic()-start,3),score=score(labels,ref),objective=measure,count=count)),flush=True)
