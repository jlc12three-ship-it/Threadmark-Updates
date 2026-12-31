"""No new model inference: learn conservative selection across recorded views.
Keep every copy of the target recording out of both fitting and calibration.
Treat measured inference seconds as historical Windows pipeline cost and
report local selection overhead separately (not an end-to-end benchmark).
"""
from pathlib import Path
import sys,time,json
from collections import Counter,defaultdict
import numpy as np
from scipy.special import expit
from learned_ranker132 import candidates,training_labels,fit,apply
from evidence124 import load_logs
from overlap_metrics124 import overlap_metrics

def score(model,a):
    if not a:return np.zeros(0)
    mu,sd,w=model
    return expit(np.c_[np.ones(len(a)),np.clip((np.stack([q['x'] for q in a])-mu)/sd,-6.,6.)]@w)

def calibrate(train):
    # Thresholds chosen from other RECORDINGS' predictions, not from the
    # same actions used to fit the model. Multi-run copies share a fold.
    cases=sorted({c for c,_,_ in train});rows=[]
    for c in cases:
        subset=[(x,a,y) for x,a,y in train if x!=c]
        if not any(a for _,a,_ in subset):continue
        model,_,_=fit(subset)
        for x,a,y in train:
            if x!=c:continue
            rows.extend((c,q['kind'],float(p),float(v)) for q,p,v in zip(a,score(model,a),y))
    th={};summary={}
    for kind in ('add','identity','replace'):
        q=[r for r in rows if r[1]==kind];weighted=Counter(r[0] for r in q)
        best=None
        for limit in (.35,.45,.50,.60,.70,.80,.90,.95,.99):
            yes=[r for r in q if r[2]>=limit]
            if not yes:continue
            good=sum(r[3]/weighted[r[0]] for r in yes);total=sum(1/weighted[r[0]] for r in yes)
            if len(yes)<5 or good/total<.68:continue
            # Reward expected correct words, penalize false insertions
            # and speaker changes. No training thresholds from target.
            gain=2*good-total
            row=(gain,good,limit,good/total,len(yes))
            if best is None or row>best:best=row
        th[kind]=best[2] if best is not None else .99
        summary[kind]=dict(threshold=th[kind],oofPrecision=best[3] if best else None,oofAccepted=best[4] if best else 0)
    return th,summary

def replay(data):
    prepared=[]
    for run,e in data:
        # At most one incremental acoustic view. No paying for all
        # separators simply to select a few extra words.
        for k,v in e['views'].items():
            if k=='native' or k.endswith('-harmonic') or k=='packed-hard':continue
            views={'native':e['views']['native'],k:v}
            t=time.monotonic();a=candidates(e['base'],e['turns'],views);candidate_seconds=time.monotonic()-t
            y=training_labels(e,a);prepared.append((run,e,k,views,a,y,candidate_seconds))
    cache={};bases={}
    for run,e,k,v,a,y,dt in prepared:
        case=e['case']
        if case not in cache:
            train=[(other['case'],acts,labels) for _,other,_,_,acts,labels,_ in prepared if other['case']!=case]
            model,_,fs=fit(train);th,cal=calibrate(train);cache[case]=(model,th,fs,cal)
        model,th,fs,cal=cache[case]
        if (run,case) not in bases:
            m=overlap_metrics(e['ref'],e['base'],e['turns'])
            bases[run,case]=m
            print('RANKER135_BASE',json.dumps(dict(run=run,case=case,metrics=m,seconds=e['baseSeconds'])),flush=True)
        for policy,limits in [('oof',th),('balanced',dict(add=.5,identity=.5,replace=.99)),('recall',dict(add=.40,identity=.40,replace=.99))]:
            t=time.monotonic();out,stats=apply(e['base'],e['turns'],a,model,limits,False);local=dt+time.monotonic()-t
            cost=e['baseSeconds']+sum(x['seconds'] for x in v.values())
            m=overlap_metrics(e['ref'],out,e['turns'])
            print('RANKER135_RESULT',json.dumps(dict(run=run,case=case,view=k,policy=policy,metrics=m,capturedPipelineSeconds=cost,localSelectionSeconds=local,estimatedSpeed=e['duration']/(cost+local),stats=stats,train=fs,calibration=cal,candidates=len(a),oracleCorrectActions=int(y.sum()))),flush=True)

if __name__=='__main__':
    folder=Path(__file__).resolve().parent/'evidence';data=[]
    for run in ('packed125','harmonic126','pairlearn131','ack133','precondition134'):
        paths=sorted(folder.glob(run+'-*.log'))
        if paths:data.extend((run,e) for e in load_logs(paths).values())
    assert len({e['case'] for _,e in data})==6
    replay(data)
