"""Frozen-output paired native decoder confidence test and disjoint residual calibration.
No text or acoustic evidence is exported. Confidence is measured, never invented.
Candidate correction is restricted to acoustically emitted overlap words.
"""
from pathlib import Path
import sys,os,time,json,tempfile,wave
from collections import Counter
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/p) for p in ('engine123','engine122','engine121','engine120','engine119','engine118','engine114','prior/speech')]+[str(APP/'engine'),str(APP)]
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
import packed_target_plan as packing
import adaptive_dilation148 as dil
from posterior_mask_fast162 import prepare
from local_overlap_fusion import local_merge
from overlap_metrics124 import overlap_metrics
from learned_ranker132 import training_labels
import sequence147 as seq
import speaker139 as sp
SR=packing.SR
FIELDS=('minGap','meanGap','minLogP','meanLogP','minBlankMargin')
def mdl(c):return tuple(np.asarray(c[k]) for k in ('mean','scale','coefficients'))
def features(a):
    c=a['word'].get('acousticConfidence')
    if c is None:return None
    f=np.asarray([c[k] for k in FIELDS]+[np.log1p(c['count'])],float)
    if not np.all(np.isfinite(f)) or c['count']<=0:raise ValueError('invalid confidence observation')
    return f
def offset(p):
    p=np.clip(p,1e-5,1-1e-5);return np.log(p/(1-p))
def fit_residual(rows):
    data=[(case,features(a),p,y) for case,acts,pp,yy in rows for a,p,y in zip(acts,pp,yy) if features(a) is not None]
    cases=Counter(q[0] for q in data)
    if not data:return None,dict(rows=0,cases=0,positive=0)
    X=np.stack([q[1] for q in data]);o=offset(np.asarray([q[2] for q in data]));y=np.asarray([q[3] for q in data])
    weight=np.array([1/cases[q[0]] for q in data]);weight/=weight.sum()
    mu=np.sum(weight[:,None]*X,axis=0);sd=np.maximum(.1,np.sqrt(np.sum(weight[:,None]*(X-mu)**2,axis=0)))
    Z=np.c_[np.ones(len(X)),np.clip((X-mu)/sd,-6,6)]
    def loss(w):
        logit=o+Z@w
        return float(np.sum(weight*(np.logaddexp(0,logit)-y*logit))+.05*np.sum(w*w)), Z.T@(weight*(expit(logit)-y))+.1*w
    r=minimize(loss,np.zeros(Z.shape[1]),jac=True,method='L-BFGS-B')
    if not r.success or not np.all(np.isfinite(r.x)):raise ValueError('nonconvergent confidence model')
    return (mu,sd,r.x),dict(rows=len(data),cases=len(cases),positive=int(y.sum()))
def predict(model,acts,p):
    result=p.copy()
    if model is None:return result
    mu,sd,w=model
    for i,a in enumerate(acts):
        x=features(a)
        if x is not None:result[i]=expit(offset(p[i])+np.clip(np.r_[1.,np.clip((x-mu)/sd,-6,6)]@w,-1.5,1.5))
    return result
def test():
    def a(z):return dict(word=dict(acousticConfidence=dict(count=2,minGap=z,meanGap=z,minLogP=-.1,minBlankMargin=z,meanLogP=-.2)))
    A=[a(-5),a(5),dict(word={})];p=np.array([.5,.5,.37])
    m,s=fit_residual([('a',A,p,np.array([0,1,0])),('b',A,p,np.array([0,1,0]))])
    q=predict(m,A,p);assert q[0]<.5<q[1] and q[2]==p[2] and s['cases']==2
    print('CONFIDENCE163_TESTS_PASS',flush=True)
def plain(words):return [(w['text'],w['start'],w['end'],w['speaker']) for w in words]
def select(e,acts,p,cv):
    tick=time.monotonic();out,s=seq.apply(e['base'],e['turns'],acts,p,.30,.70)
    out,ss=sp.apply(out,sp.candidates(out,e['turns'],e['views']),mdl(cv),.57,.46,.10)
    return out,dict(sequence=s,speaker=ss),time.monotonic()-tick
def score(e,kind,out,seconds,detail):
    print('CONFIDENCE163_RESULT',json.dumps(dict(case=e['case'],variant=kind,metrics=overlap_metrics(e['ref'],out,e['turns']),seconds=seconds,speed=e['duration']/seconds,details=detail)),flush=True)
def trial(name,fmt,audio,ref,cv,scv,index):
    from vox_trial import native_pipeline
    from rawpair124 import fused
    from risk_recheck144 import Worker
    duration=len(audio)/SR
    with tempfile.TemporaryDirectory() as d:
        folder=Path(d);tick=time.monotonic();prior=os.environ.get('TM_RAW_ACTIVITY');os.environ['TM_RAW_ACTIVITY']='1'
        try:raw,_,_=native_pipeline(fmt,audio,folder,.20)
        finally:
            if prior is None:os.environ.pop('TM_RAW_ACTIVITY',None)
            else:os.environ['TM_RAW_ACTIVITY']=prior
        turns=raw['diarization'];base=fused(raw['draft'],raw['conditioned'],turns);bt=time.monotonic()-tick
        e=dict(case=name,ref=ref,turns=turns,duration=duration)
        score(e,'native-baseline',base,bt,{})
        tick=time.monotonic();plan,ps=packing.plan(audio,turns,base,.36);wav,v,maps,vs=dil.virtual(audio,plan)
        cores=[(a/SR,b/SR) for q in maps for a,b in q['cores']]
        st=prepare(raw,len(audio),turns,v,maps);pt=time.monotonic()-tick
        rows={}
        # Alternate measured order to mitigate warm-up bias.
        modes=['posterior','posterior-confidence']
        if index%2:modes.reverse()
        with Worker(fmt,folder,'packed_worker163') as worker:
            for mode in modes:
                tick=time.monotonic();read=worker.read(wav,v,mode=mode);wd,rejected=dil.restore(read['words'],maps)
                if mode.endswith('confidence'):
                    assert all(features(dict(word=w)) is not None for w in wd)
                out,_,fs=local_merge(base,wd,turns,cores,False)
                views={'native':dict(family='native',seconds=0.,words=raw['conditioned'],turns=turns,cores=[(0.,duration)]),'packed':dict(family='packed',seconds=0.,words=wd,turns=turns,cores=cores)}
                acts=seq.candidate_actions(out,turns,views)
                dt=bt+pt+worker.boot+time.monotonic()-tick
                e1=dict(e,base=out,views=views)
                result,stats,sel=select(e1,acts,seq.probabilities(mdl(scv),acts),cv)
                rows[mode]=dict(e=e1,words=wd,acts=acts,result=result,cost=dt,selection=sel,stats=stats,decoded=read['decodedSeconds'])
        a,b=rows['posterior'],rows['posterior-confidence']
        assert plain(a['words'])==plain(b['words']) and plain(a['result'])==plain(b['result']),'confidence changed native output'
        for mode,row in rows.items():
            row['cost']+=worker.closeSeconds
            score(e,mode+'-frozen',row['result'],row['cost']+row['selection'],dict(row['stats'],decodedSeconds=row['decoded'],mask=st))
        b['labels']=training_labels(dict(e,base=b['e']['base']),b['acts'])
        print('CONFIDENCE163_COVERAGE',json.dumps(dict(case=name,mappedWords=len(b['words']),actions=len(b['acts']),confidenceActions=sum(features(a) is not None for a in b['acts']),positives=int(b['labels'].sum()))),flush=True)
        return b
def main():
    test()
    if '--test' in sys.argv:return
    from fixtures import DIR
    from meeting_fixed import prepare as fixture
    import maptask
    cv=json.loads((ROOT/'engine123/speaker143-cv.json').read_text());scv=json.loads((ROOT/'engine123/sequence147-cv.json').read_text());fmt=os.environ['TM_INT_FORMAT'];entries=[]
    cases=[('AMI-'+n,lambda n=n,s=s:fixture(n,DIR,s,120)) for n,s in (('ES2004a',780),('ES2011a',730),('ES2009a',1130))]+[('MapTask-'+c[0],lambda c=c:maptask.prepare(c,DIR,APP/'models'/'fixture-lab')) for c in maptask.DEV]
    for i,(name,prep) in enumerate(cases):
        try:
            ref=prep()
            with wave.open(str(DIR/'meeting.wav'),'rb') as f:
                assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,SR,2);audio=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(np.float32)/32768
            assert name not in cv[name]['trainingCases'] and name not in scv[name]['trainingCases']
            entries.append(trial(name,fmt,audio,ref,cv[name],scv[name],i))
        except Exception as e:
            print('CONFIDENCE163_FAILURE',name,type(e).__name__,str(e)[:250],flush=True);import traceback;traceback.print_exc()
    if len(entries)!=6:raise SystemExit('incomplete actual development benchmark')
    for row in entries:
        e=row['e'];c=e['case'];m0=mdl(scv[c]);acts=row['acts']
        # Same disjoint frozen model used for every training row: it has
        # never seen the held-out scored recording, even indirectly.
        other=[(q['e']['case'],q['acts'],seq.probabilities(m0,q['acts']),q['labels']) for q in entries if q['e']['case']!=c]
        assert len(other)==5
        m,s=fit_residual(other);tick=time.monotonic()
        p=predict(m,acts,seq.probabilities(m0,acts));dt=time.monotonic()-tick
        out,stats,sel=select(e,acts,p,cv[c])
        score(e,'confidence-disjoint-calibrated',out,row['cost']+dt+sel,dict(stats,training=s,calibrationSeconds=dt))
if __name__=='__main__':main()
