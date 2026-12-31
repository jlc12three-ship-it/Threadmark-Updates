"""Recording-disjoint supervised word recovery research.
Train exclusively on annotated, clear speech of OTHER development recordings.
A completely held-out natural conversation contributes no training labels,
calibration thresholds, or lexical training templates; its own native diarization
and observed unannotated audio only govern speaker extraction at inference.
"""
from pathlib import Path
import sys,time,json
from collections import defaultdict,Counter
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'engine123'))
import numpy as np
import ack_templates133 as ack
import ack_trial133 as route
import overlap124 as core
import adaptive_overlap as adaptive
from vox_trial import SR,enrollment
from lattice import key,mid,intersection
from scoring import tokens
from overlap_metrics124 import overlap_metrics

GRID=np.linspace(0.,1.,24)
WARP=np.stack([np.interp(GRID,[0.,.5,1.],[0.,x,1.]) for x in (.32,.40,.50,.60,.68)])

def training_examples(audio,ref):
    result=defaultdict(list)
    for a,b,w,s in ref:
        k=tokens(w)
        if len(k)!=1 or not .075<=b-a<=.85:continue
        # Annotation labels permitted ONLY inside the disjoint training
        # fold. No isolated headset channel used; the source is mixed mono.
        if any(t!=s and min(b+.035,y)-max(a-.035,x)>.015 for x,y,_,t in ref):continue
        label=k[0] if k[0] in ack.ACK else '<other>'
        f=ack.features(audio[max(0,int((a-.01)*SR)):min(len(audio),int((b+.01)*SR))])
        if f is not None:result[label].append(f)
    out=[]
    for k,v in sorted(result.items()):
        count=min(len(v),48 if k=='<other>' else 24)
        out.extend((k,v[i]) for i in np.linspace(0,len(v)-1,count,dtype=int))
    return out

def normalized(f,mu,sd):
    return np.clip((f-mu)/sd,-5.,5.)

def samples(f):
    n=len(f)
    return f[np.rint(GRID*(n-1)).astype(int)],f[np.rint(WARP*(n-1)).astype(int)]

def fit(folds):
    rows=[(k,v) for _,examples in folds for k,v in examples]
    if len(rows)<16 or len({k for k,v in rows})<2:return None
    f=np.concatenate([v for k,v in rows]);mu=f.mean(axis=0);sd=np.maximum(f.std(axis=0),.30)
    labels=[];size=[];linear=[];warped=[]
    counts=Counter(k for k,v in rows)
    for k,v in rows:
        if k!='<other>' and counts[k]<3:continue
        a,b=samples(normalized(v,mu,sd));labels.append(k);size.append(len(v));linear.append(a);warped.append(b)
    if len(set(labels))<2:return None
    return dict(mu=mu,sd=sd,labels=np.array(labels),size=np.asarray(size),linear=np.asarray(linear),warped=np.asarray(warped))

def predict(f,model):
    if f is None or model is None:return None
    a,b=samples(normalized(f,model['mu'],model['sd']))
    # Symmetric bounded elastic distance, vectorized over all examples.
    left=np.mean((model['warped']-a[None,None,:,:])**2,axis=(2,3)).min(axis=1)
    right=np.mean((model['linear'][:,None,:,:]-b[None,:,:,:])**2,axis=(2,3)).min(axis=1)
    d=np.minimum(left,right)
    ratio=np.maximum(model['size']/len(f),len(f)/model['size'])
    d[ratio>2.15]=1e6
    rows=[]
    for k in set(model['labels']):
        v=np.sort(d[model['labels']==k])
        # Average closest two, avoid accepting one coincidental example.
        distance=float(np.mean(v[:min(2,len(v))]));rows.append((distance,k))
    rows.sort()
    if len(rows)<2:return None
    distance,k=rows[0];margin=(rows[1][0]-distance)/max(.03,rows[1][0])
    return k,distance,float(margin)

def calibrate(folds):
    # Inner recording-disjoint predictions on training clips only.
    rows=[]
    for case,examples in folds:
        model=fit([(n,x) for n,x in folds if n!=case])
        if model is None:continue
        for k,v in examples:
            p=predict(v,model)
            if p is not None and p[0]!='<other>':rows.append((p[0],p[1],p[2],p[0]==k,case))
    best=None
    for a in sorted({x[1] for x in rows if x[3]}):
        for b in (.05,.10,.15,.20,.30,.40):
            take=[x for x in rows if x[1]<=a and x[2]>=b]
            correct=sum(x[3] for x in take)
            if correct<5 or correct/max(1,len(take))<.80:continue
            verified={k for k in set(x[0] for x in take) if sum(x[0]==k and x[3] for x in take)>=2}
            take=[x for x in take if x[0] in verified]
            correct=sum(x[3] for x in take)
            if correct<5 or correct/max(1,len(take))<.80 or len({x[4] for x in take if x[3]})<2:continue
            rank=(correct,-len(take),-a,b)
            if best is None or rank>best[0]:best=(rank,a,b,verified,take)
    m=fit(folds)
    if best is None or m is None:return None,dict(trainingCases=len(folds),examples=sum(len(x) for _,x in folds),eligible=len(rows),reason='disjoint calibration rejected')
    _,a,b,verified,take=best
    return (m,a,b,verified),dict(trainingCases=len(folds),examples=sum(len(x) for _,x in folds),classes=len(verified),validationAccepted=len(take),validationCorrect=sum(x[3] for x in take),maxDistance=a,minMargin=b)

def refine(audio,base,turns,embedder,trained):
    t=time.monotonic();model,limit,margin,verified=trained
    labels,m,seed=enrollment(audio,turns,base);anchors=core.anchors(embedder,audio,labels,m,seed)
    spectral,noise=adaptive.train(audio,turns)
    chosen,plan=route.propose(audio,labels,m,base,spectral,set(labels),cap=.25)
    isolated,stats=route.isolate(embedder,audio,turns,labels,m,anchors,spectral,noise,chosen)
    out=list(base);added=[];veto=Counter()
    for a,b,who,clip,method in sorted(isolated,key=lambda q:q[0]):
        p=predict(ack.features(clip),model)
        if p is None or p[0] not in verified or p[1]>limit or p[2]<margin:veto['classifierRejected']+=1;continue
        w=dict(start=a/SR,end=b/SR,text=p[0],speaker=who)
        if any(key(q)==key(w) and abs(mid(q)-mid(w))<.45 for q in out):veto['echo']+=1;continue
        if any(q.get('speaker') in (who,None) and intersection(q,w)>.025 for q in out if key(q)):veto['conflict']+=1;continue
        out.append(w);added.append(w)
    return sorted(out,key=lambda w:(w['start'],w['end'])),added,dict(plan,identity=stats,veto=dict(veto)),time.monotonic()-t

def run(name,audio,ref,prepared,embedder,folds):
    # Caller supplies only other-recording examples. Explicit hard failure
    # if a duplicate case is ever accidentally supplied.
    assert name not in {n for n,_ in folds} and len({n for n,_ in folds})==len(folds)
    raw,base,base_t=prepared;turns=raw['diarization'];tick=time.monotonic();trained,stats=calibrate(folds);training_time=time.monotonic()-tick
    if trained is None:out=base;added=[];extra=0.;details={}
    else:out,added,details,extra=refine(audio,base,turns,embedder,trained)
    length=len(audio)/SR
    # Training is offline dev only; report exactly actual runtime candidate
    # seconds and separately log training cost, not include model training
    # as if it had happened in a user's desktop queue.
    for label,words,secs in [('baseline',base,base_t),('cross-recording-ack',out,base_t+extra)]:
        print('SUPERVISED137_RESULT',json.dumps(dict(case=name,variant=label,metrics=overlap_metrics(ref,words,turns),categories=route.category_score(ref,words,turns),seconds=secs,speed=length/secs,trainingSeconds=training_time,stats=stats,added=len(added),recovery=details)),flush=True)

def test():
    rows=[]
    for j,(k,hz) in enumerate((('yes',350),('no',650),('<other>',1100))):
        for i in range(5):
            t=np.arange(int((.25+i*.008)*SR))/SR
            x=(.12*np.sin(2*np.pi*(hz*t+12*t*t))+.03*np.sin(4*np.pi*hz*t))*np.hanning(len(t))
            rows.append((k,ack.features(x)))
    folds=[('a',rows),('b',rows),('c',rows)]
    m=fit(folds);assert m is not None
    assert predict(rows[1][1],m)[0]=='yes'
    trained,stats=calibrate(folds);assert trained is not None,stats
    print('SUPERVISED137_TESTS_PASS',flush=True)
