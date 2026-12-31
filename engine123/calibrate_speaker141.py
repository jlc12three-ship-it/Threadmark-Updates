"""Freeze a compact speaker-attribution model using recording-disjoint
out-of-fold calibration. No lexical IDs, raw transcripts or source audio
are saved in the numerical model. Development-only until qualification.
"""
from pathlib import Path
import sys,json,time
from collections import defaultdict,Counter
import numpy as np
from speaker139 import candidates,training_labels,predictions,apply
from learned_ranker132 import fit
from evidence124 import load_logs
from local_overlap_fusion import local_merge
from overlap_metrics124 import overlap_metrics

def prepare(data):
    rows=[]
    for run,e in data:
        options=[('native',{'native':e['views']['native']})]
        for k,v in e['views'].items():
            if k in ('adaptive','tasnet','pairlearn','packed-primed','packed-native','packed-enhanced','normal','dilated','singlepass'):
                options.append((k,{'native':e['views']['native'],k:v}))
        for policy,views in options:
            t=time.monotonic();base=e['base']
            if policy!='native':
                v=views[policy];base=local_merge(base,v['words'],v['turns'],v['cores'],False)[0]
            a=candidates(base,e['turns'],views);ct=time.monotonic()-t
            y=training_labels(e['ref'],base,e['turns'],a)
            rows.append(dict(run=run,e=e,case=e['case'],view=policy,views=views,base=base,a=a,y=y,ct=ct))
    return rows

def train(rows):
    return fit([(q['case'],q['a'],q['y']) for q in rows])[0]

def oof(rows):
    cases=sorted({q['case'] for q in rows});records=[]
    for c in cases:
        model=train([q for q in rows if q['case']!=c])
        for q in rows:
            if q['case']!=c:continue
            scores=predictions(model,q['a']);groups=defaultdict(list)
            for i,a in enumerate(q['a']):groups[a['index']].append((float(scores[i]),a['who'],float(q['y'][i])))
            for i,g in groups.items():
                if len(g)<2:continue
                g.sort(reverse=True);score,who,good=g[0];old=q['base'][i].get('speaker')
                if who==old:continue
                oldgood=max((v for _,k,v in g if k==old),default=0.)
                records.append(dict(case=c,known=old is not None,score=score,margin=score-g[1][0],good=good,oldgood=oldgood))
    return records

def thresholds(rows):
    records=oof(rows);out={};stats={}
    # Choose a different abstention threshold for unknown vs already
    # assigned words; both use one shared model. Weight by unique case,
    # not by number of repeated captures of a recording.
    best=[]
    for margin in (.08,.12,.16,.20,.24):
        policies={};audit={};totalgain=0.
        for known in (False,True):
            rr=[r for r in records if r['known']==known];counts=Counter(r['case'] for r in rr)
            choice=None
            for limit in (.40,.46,.50,.55,.60,.65,.70,.75,.80,.86,.92,.99,1.0):
                take=[r for r in rr if r['score']>=limit and r['margin']>=margin]
                if not take:continue
                good=sum(r['good']/counts[r['case']] for r in take);old=sum(r['oldgood']/counts[r['case']] for r in take);n=sum(1./counts[r['case']] for r in take)
                # Unknown-speaker output has real utility only if confidence
                # is high enough to avoid littering transcript with guesses.
                if len(take)<6 or good/n<(.75 if known else .65) or good-old<=0:continue
                score=(good-old,good/n,-limit)
                if choice is None or score>choice[0]:choice=(score,limit,len(take),good/n,good-old)
            k='known' if known else 'unknown'
            policies[k]=choice[1] if choice else 1.
            audit[k]=dict(accepted=choice[2],precision=choice[3],benefit=choice[4]) if choice else dict(accepted=0,precision=None,benefit=0.)
            totalgain+=audit[k]['benefit']
        best.append((totalgain,margin,policies,audit))
    _,margin,p,audit=max(best,key=lambda q:(q[0],q[1]))
    p['margin']=margin
    return p,audit

def run(data,output):
    rows=prepare(data);cache={}
    for q in rows:
        c=q['case']
        if c not in cache:
            tr=[x for x in rows if x['case']!=c]
            model=train(tr);th,cal=thresholds(tr);cache[c]=(model,th,cal)
        model,th,ca=cache[c];e=q['e'];t=time.monotonic()
        out,stats=apply(q['base'],q['a'],model,th['known'],th['unknown'],th['margin']);local=q['ct']+time.monotonic()-t
        wall=e['baseSeconds']+sum(v['seconds'] for v in q['views'].values())
        print('CALIBRATED141_RESULT',json.dumps(dict(run=q['run'],case=c,view=q['view'],metrics=overlap_metrics(e['ref'],out,e['turns']),baseline=overlap_metrics(e['ref'],q['base'],e['turns']),seconds=wall,localSelectionSeconds=local,stats=stats,thresholds=th,cal=ca)),flush=True)
    model=train(rows);th,ca=thresholds(rows);mu,sd,w=model
    result=dict(schema=1,featureCount=len(mu),mean=mu.tolist(),scale=sd.tolist(),coefficients=w.tolist(),thresholds=th,
                trainingScope='six fixed mixed-mono development clips; each copy excluded during out-of-fold calibration',trainingRecordings=sorted({q['case'] for q in rows}),outOfFold=ca)
    output.write_text(json.dumps(result,separators=(',',':'),allow_nan=False))
    print('CALIBRATED141_MODEL',json.dumps(dict(features=len(mu),thresholds=th,calibration=ca,examples=sum(len(q['a']) for q in rows))),flush=True)
if __name__=='__main__':
    folder=Path(__file__).resolve().parent/'evidence';data=[]
    for runname in ('packed125','harmonic126','pairlearn131','precondition134','dilation136','singlepass138'):
        paths=sorted(folder.glob(runname+'-*.log'))
        if paths:data.extend((runname,e) for e in load_logs(paths).values())
    assert len({e['case'] for _,e in data})==6
    run(data,Path(__file__).resolve().parent/'speaker141-candidate.json')
