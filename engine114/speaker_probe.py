"""Inspect anonymous count selection on real multi-party speech without ASR."""
import sys,json,os,wave
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import silhouette_score
APP=Path.cwd()
sys.path[:0]=[str(APP/'engine'),str(APP),str(Path(__file__).parent)]
from meeting_fixture import prepare,tokens
from transcription_overlap import decode_audio,SAMPLE_RATE
from recording import detect_bounded
from recluster_speakers import extract_embeddings,cluster,label_turns,means
from speaker_turns import exclusive_regions
import model_cache,voice_runtime

def score(turns,reference):
    tracks=sorted({t['speaker'] for t in turns if t['speaker'] is not None})
    counts=np.zeros((4,len(tracks)),dtype=int)
    unassigned=0
    for a,b,word,ch in reference:
        midpoint=(a+b)/2
        active={t['speaker'] for t in turns if t['start']<=midpoint<t['end']}
        if len(active)==1 and next(iter(active)) in tracks:
            counts['ABCD'.index(ch),tracks.index(next(iter(active)))]+=len(tokens(word))
        else:
            unassigned+=len(tokens(word))
    if counts.size:
        i,j=linear_sum_assignment(counts,maximize=True);good=int(counts[i,j].sum())
    else:good=0
    return dict(labels=len(tracks),correct=good,assigned=int(counts.sum()),unclear=unassigned)

def inspect(meeting,kind):
    words=prepare(meeting,APP.parent.parent/'samples',kind)
    with wave.open(str(APP.parent.parent/'samples/meeting.wav'),"rb") as source:
        audio=np.frombuffer(source.readframes(source.getnframes()),dtype="<i2").astype(np.float32)/32768.0
    folder=model_cache.installed(APP/'models','speakers')
    if folder is None:folder=model_cache.prepare(APP/'models','base.en',0,lambda *a:None)['speakers']
    with voice_runtime.session():
        turns=detect_bounded(audio,folder/'segmentation.onnx',str(folder/'embedding.onnx'),lambda *a:0)
        indices,vectors=extract_embeddings(audio,turns,str(folder/'embedding.onnx'))
    by=defaultdict(list)
    for j,i in enumerate(indices):by[turns[i]['speaker']].append(j)
    native={int(k):len(v) for k,v in by.items()}
    reg=exclusive_regions(turns,len(audio))
    durations={int(k):round(sum(t['end']-t['start'] for t in turns if t['speaker']==k),1) for k in {t['speaker'] for t in turns}}
    print('NATIVE',json.dumps(dict(meeting=meeting,kind=kind,turns=len(turns),vectors=len(vectors),native=native,durations=durations,**score(turns,words))),flush=True)
    for name,ids in by.items():
        x=vectors[ids]
        s=x@x.T
        print('TRACK',int(name),'n',len(ids),'exclusive seconds',
              [round(sum(b-a for a,b in reg[indices[j]])/SAMPLE_RATE,1) for j in ids],
              'internal',np.round(s[~np.eye(len(ids),dtype=bool)],2).tolist() if len(ids)<=8 else
              [round(float(np.min(s)),2),round(float(np.median(s)),2)],flush=True)
    for k in [None,1,2,3,4,5,6]:
        ids=cluster(vectors,k)
        n=len(set(ids))
        if n>1:
            centers=means(vectors,ids)
            max_cross=round(float(np.max(centers@centers.T-np.eye(n))),3)
            sil=round(float(silhouette_score(vectors,ids,metric='cosine')),3)
            groups=[]
            for group in sorted(set(ids)):
                own=np.flatnonzero(ids==group)
                bank=vectors[own]
                loo=[]
                for row in own:
                    other=vectors[own[own!=row]]
                    if not len(other):continue
                    v=other.mean(0);v/=max(1e-8,np.linalg.norm(v))
                    fit=float(vectors[row]@v)
                    alt=max(float(vectors[row]@centers[g]) for g in range(n) if g!=group)
                    loo.append([round(fit,2),round(fit-alt,2)])
                groups.append(dict(size=len(own),native=dict(Counter(int(turns[indices[j]]['speaker']) for j in own)),
                                    duration=round(sum(sum(b-a for a,b in reg[indices[j]])/SAMPLE_RATE for j in own),1),
                                    loo=loo if len(loo)<=15 else np.quantile(loo,[0,.25,.5,1],axis=0).round(2).tolist()))
        else:
            max_cross=sil=None;groups=[]
        actual=label_turns(turns,indices,vectors,k)
        print('PARTITION',json.dumps(dict(k=k,estimated=n,sil=sil,maxCross=max_cross,groups=groups,**score(actual,words))),flush=True)

if __name__=='__main__':
    os.environ['THREADMARK_HOME']=str(APP.parent.parent/'samples/home')
    inspect(os.getenv('QA_MEETING','ES2004a'),os.getenv('QA_KIND','balanced'))
