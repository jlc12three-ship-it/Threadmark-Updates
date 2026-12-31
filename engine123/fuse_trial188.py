"""Overlap-only lexical arbitration on actual multi-view observations.
Candidates and features use no annotation. Labels are offline and derive
from exact timed speaker matching on five other development recordings.
No test-recording feature/label leakage into its model, no lexical IDs,
no generated words, no writing of training examples or hypotheses.
"""
from pathlib import Path
import sys,os,time,json,tempfile,wave
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/p) for p in ('engine123','engine122','engine121','engine120','engine119','engine118','engine114','prior/speech')]+[str(APP/'engine'),str(APP)]
from collections import defaultdict,Counter
import numpy as np
from scipy.special import expit
from cover177 import plan_grouped,SR
from cover_trial177 import controller
from combo_trial180 import read
from shared166 import acoustic,select
from joint_verify168 import verify
from learned_ranker132 import fit
from posterior158 import checked
from lattice import key,mid,width,word_support,intersection
from local_overlap_fusion import overlap,conflict
from overlap_metrics124 import overlap_metrics
from audit185 import rows,match,identity_map,audit
from scoring import reference_rows,overlapping
def same(a,b,dt=.32):return key(a)==key(b) and abs(mid(a)-mid(b))<=dt
def modifiable(w,turns):
    if w.get('speaker') is not None:return overlap(w,turns)
    return sum(v>=.18 for v in word_support(w,turns).values())>=2
def probability(words):
    c=[q['jointConfidence'] for q in words if 'jointConfidence' in q]
    return (max((v['minP'] for v in c),default=0.),max((v['meanP'] for v in c),default=0.),bool(c))
def candidates(base,turns,views,p,cores):
    # All source observations are actual acoustic outputs; correlated
    # conditioned/native/packed views count as one model family.
    obs=defaultdict(list)
    families={'native':'conditioned','packed':'conditioned','primary':'conditioned','joint-greedy':'joint','joint-recall':'joint'}
    for name,words in views.items():
        for w in words:
            if w.get('speaker') is not None and len(key(w))==1 and .035<=width(w)<=1.6 and overlap(w,turns):
                obs[key(w)].append((w,name,families[name]))
    clusters=[]
    for token,items in obs.items():
        group=[]
        for x in sorted(items,key=lambda q:mid(q[0])):
            if group and mid(x[0])-mid(group[0][0])>.32:clusters.append(group);group=[]
            group.append(x)
        if group:clusters.append(group)
    def votes(w,who=None):
        if who is None:who=w.get('speaker')
        return [(q,n,g) for q,n,g in obs.get(key(w),[]) if q['speaker']==who and same(q,w,.30)]
    def fcount(v):return len({g for _,_,g in v})
    def vcount(v):return len({n for _,n,_ in v})
    def post(w,s):
        if s is None:return (0.,0.,0.)
        lo=max(0,min(len(p)-1,int(w['start']*100)));hi=min(len(p),max(lo+1,int(np.ceil(w['end']*100))))
        if hi<=lo:return (0.,0.,0.)
        a=p[lo:hi,s];b=np.max(np.delete(p[lo:hi],s,axis=1),axis=1) if p.shape[1]>1 else np.zeros_like(a)
        return (float(a.mean()),float(a.max()),float((a-b).mean()))
    actions=[]
    for event,c in enumerate(clusters):
        by=defaultdict(list)
        for w,n,g in c:by[w['speaker']].append((w,n,g))
        for who,v in by.items():
            center=float(np.median([mid(q) for q,_,_ in v]))
            # Choose an actually observed clock; prefer genuine joint
            # confidence only on a tie, no invented median timestamp.
            w,_,_=min(v,key=lambda q:(abs(mid(q[0])-center),-q[0].get('jointConfidence',{}).get('meanP',0.)))
            if any(q.get('speaker')==who and same(q,w,.38) for q in base):continue
            near=[(i,q) for i,q in enumerate(base) if same(q,w,.38)]
            peers=[(i,q) for i,q in enumerate(base) if q.get('speaker') in (None,who) and conflict(q,w)]
            other=[q for q in base if q.get('speaker') not in (None,who) and intersection(q,w)>.025]
            left=[q for q in base if q.get('speaker')==who and .05<mid(w)-mid(q)<1.2 and votes(q)]
            right=[q for q in base if q.get('speaker')==who and .05<mid(q)-mid(w)<1.2 and votes(q)]
            opposing=[x for k,vv in by.items() if k!=who for x in vv]
            jp=probability([q for q,_,_ in v]);op=probability([q for q,_,_ in opposing])
            ownp=post(w,who);s=word_support(w,turns);targetcore=any(k==who and a<=mid(w)<b for a,b,k in cores)
            common=[fcount(v),vcount(v),fcount(opposing),vcount(opposing),int('joint' in {g for _,_,g in v}),*jp,*op,
                width(w),float(np.std([mid(q) for q,_,_ in v])),s.get(who,0.),max((v for k,v in s.items() if k!=who),default=0.),*ownp,
                len(other),len(peers),len(near),len(left),len(right),min((abs(mid(q)-mid(w)) for q in left),default=1.2),min((abs(mid(q)-mid(w)) for q in right),default=1.2),targetcore]
            choices=[]
            if len(near)==1:
                i,q=near[0]
                if q.get('speaker')!=who and modifiable(q,turns) and word_support(q,turns).get(who,0.)>=.55:
                    choices.append(('identity',i))
            if not near and len(peers)==1:
                i,q=peers[0]
                if q.get('speaker')==who and modifiable(q,turns) and abs(mid(q)-mid(w))<=.24:
                    choices.append(('replace',i))
            # Repeated word across voices: require two distinct real
            # model families for the candidate, not greedy/recall echo.
            if not peers and (not near or (fcount(v)>=2 and bool(other))):
                choices.append(('add',None))
            for kind,old in choices:
                q=base[old] if old is not None else None;oldv=votes(q) if q is not None else []
                oldp=post(w,q.get('speaker')) if q is not None else (0.,0.,0.)
                oldc=probability([x for x,_,_ in oldv])
                f=np.asarray([kind=='identity',kind=='add',kind=='replace',*common,*oldp,*oldc,fcount(oldv),vcount(oldv),
                              abs(mid(q)-mid(w)) if q is not None else 0.,width(q) if q is not None else 0.,q is not None and q.get('speaker') is None],float)
                actions.append(dict(event=event,kind=kind,old=old,word=dict(w),x=f,duplicateAllowed=bool(near and fcount(v)>=2)))
    return actions
def one(base,action):
    out=[dict(w) for w in base];j=action['old'];w=action['word']
    if action['kind']=='identity':out[j]['speaker']=w['speaker']
    elif action['kind']=='replace':out[j]=dict(w)
    else:out.append(dict(w))
    return out
def label(ref,base,turns,actions):
    rr=sorted(reference_rows(ref),key=lambda q:(q[1],q[3]));hh=rows(base,turns);ov=overlapping(rr)
    pp=match(rr,hh);mp=identity_map(rr,hh,pp,ov)
    def counts(h):
        p=match(rr,h);correct={i for i,j in p.items() if rr[i][3]==mp.get(h[j][3])}
        return sum(ov[i] for i in correct),sum(not ov[i] for i in correct),len(p)
    baseline=counts(hh);ys=[]
    for a in actions:
        q=counts(rows(one(base,a),turns))
        ys.append(float(q[0]>baseline[0] and q[1]>=baseline[1] and q[2]>=baseline[2]))
    return np.asarray(ys)
def apply(base,turns,actions,model,thresholds):
    out=[dict(w) for w in base];mu,sd,w=model;used=set();changed=set();stats=Counter()
    if not actions:return out,{}
    X=np.stack([q['x'] for q in actions]);pred=expit(np.c_[np.ones(len(X)),np.clip((X-mu)/sd,-6.,6.)]@w)
    for i in np.argsort(-pred,kind='stable'):
        q=actions[i];a=q['word'];kind=q['kind'];j=q['old']
        if pred[i]<thresholds[kind] or q['event'] in used:continue
        if not overlap(a,turns):continue
        if j is not None:
            if j in changed or not modifiable(out[j],turns):continue
            if kind=='identity':
                if not same(a,out[j],.38) or out[j].get('speaker')==a['speaker'] or word_support(out[j],turns).get(a['speaker'],0.)<.55:continue
                if any(k!=j and b.get('speaker')==a['speaker'] and conflict(a,b) for k,b in enumerate(out)):continue
                out[j]=dict(out[j],speaker=a['speaker'])
            else:
                if out[j].get('speaker')!=a['speaker'] or abs(mid(a)-mid(out[j]))>.24:continue
                if any(k!=j and b.get('speaker')==a['speaker'] and (same(a,b,.38) or conflict(a,b)) for k,b in enumerate(out)):continue
                out[j]=dict(a)
            changed.add(j)
        else:
            if any(b.get('speaker') in (None,a['speaker']) and (same(a,b,.38) or conflict(a,b)) for b in out):continue
            if not q['duplicateAllowed'] and any(same(a,b,.38) for b in out):continue
            out.append(dict(a))
        used.add(q['event']);stats[kind]+=1
    assert all(out[i]==b for i,b in enumerate(base) if not modifiable(b,turns))
    return sorted(out,key=lambda w:(w['start'],w['end'],-1 if w.get('speaker') is None else w['speaker'])),dict(stats)
def test():
    t=[dict(start=0.,end=3.,speaker=0),dict(start=1.,end=2.,speaker=1)]
    base=[dict(text='outside',start=.1,end=.4,speaker=0),dict(text='hello',start=1.2,end=1.5,speaker=0)]
    a=dict(text='yeah',start=1.3,end=1.45,speaker=1,jointConfidence=dict(minP=.8,meanP=.9,count=1))
    acts=candidates(base,t,dict(native=[a],packed=[],primary=[],**{'joint-greedy':[a],'joint-recall':[a]}),np.full((300,2),.8),[(1.,2.,1)])
    assert len(acts)==1 and acts[0]['kind']=='add'
    x=acts[0]['x'];out,s=apply(base,t,acts,(np.zeros_like(x),np.ones_like(x),np.r_[9.,np.zeros_like(x)]),dict(add=.5,identity=.5,replace=.5))
    assert len(out)==3 and base[0]==out[0] and s['add']==1
    ref=[(.1,.4,'outside','A'),(1.2,1.5,'hello','A'),(1.3,1.45,'yeah','B'),(2.1,2.3,'solo','B')]
    t.append(dict(start=2.1,end=2.3,speaker=1));base.append(dict(text='solo',start=2.1,end=2.3,speaker=1))
    assert label(ref,base,t,acts)[0]==1.
    print('FUSE188_TESTS_PASS',flush=True)
def trial(case,fmt,audio,ref,cv,scv):
    duration=len(audio)/SR
    with tempfile.TemporaryDirectory() as d:
        folder=Path(d);row=acoustic(fmt,folder,audio,'shared');select(row,cv,scv)
        primary=row['result'];raw=row['raw'];turns=raw['diarization'];views=row['views'];basecost=row['cost']
        t=time.monotonic();cap,headroom=controller(duration,basecost);chosen,ps=plan_grouped(audio,turns,primary,raw,cap,False,'optimal',views,selected_only=True);chosen.sort(key=lambda q:q['priority'])
        remaining=max(0.,headroom-(time.monotonic()-t))
        if remaining<1.5:ja,paths,done,rt=[],[[],[]],{},0.
        else:ja,paths,done,rt=read(folder,audio,chosen,turns,remaining,True)
        cores=[(a/SR,b/SR,s) for i in done for a,b,s in chosen[i]['cores']]
        base,detail=verify(primary,paths[1],turns,[(a,b) for a,b,s in cores],views,cv,scv,'open')
        seconds=basecost+time.monotonic()-t
        real={'native':views['native']['words'],'packed':views['packed']['words'],'primary':primary,'joint-greedy':ja,'joint-recall':paths[1]}
        t=time.monotonic();acts=candidates(base,turns,real,checked(raw,len(audio),turns),cores);feature_seconds=time.monotonic()-t
        labels=label(ref,base,turns,acts) # offline development training only
        print('FUSE188_RESULT',json.dumps(dict(case=case,variant='joint-control',metrics=overlap_metrics(ref,base,turns),seconds=seconds,speed=duration/seconds,details=dict(detail,plan=ps,actions=len(acts),trainingPositive=int(labels.sum()),diagnostic=audit(ref,base,turns,real,dict(joint=cores))))),flush=True)
        return dict(case=case,ref=ref,turns=turns,base=base,acts=acts,labels=labels,seconds=seconds,features=feature_seconds)
def main():
    test()
    if '--test' in sys.argv:return
    from fixtures import DIR
    from meeting_fixed import prepare as fixture
    import maptask
    cv=json.loads((ROOT/'engine123/speaker143-cv.json').read_text());scv=json.loads((ROOT/'engine123/sequence147-cv.json').read_text());fmt=os.environ['TM_INT_FORMAT'];failed=0;entries=[]
    cases=[('AMI-'+n,lambda n=n,s=s:fixture(n,DIR,s,120)) for n,s in (('ES2004a',780),('ES2011a',730),('ES2009a',1130))]+[('MapTask-'+c[0],lambda c=c:maptask.prepare(c,DIR,APP/'models'/'fixture-lab')) for c in maptask.DEV]
    for case,prep in cases:
        try:
            ref=prep()
            with wave.open(str(DIR/'meeting.wav'),'rb') as f:
                assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,SR,2);audio=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(np.float32)/32768
            assert case not in cv[case]['trainingCases'] and case not in scv[case]['trainingCases']
            entries.append(trial(case,fmt,audio,ref,cv[case],scv[case]))
        except Exception as e:failed+=1;print('FUSE188_FAILURE',case,type(e).__name__,str(e)[:220],flush=True);import traceback;traceback.print_exc()
    if failed or len(entries)!=6:raise SystemExit('incomplete benchmark')
    for e in entries:
        other=[(q['case'],q['acts'],q['labels']) for q in entries if q['case']!=e['case']]
        assert len(other)==5 and e['case'] not in {q[0] for q in other}
        model,strict,ds=fit(other)
        for variant,ths in [('precision',strict),('balanced',dict(identity=.35,add=.40,replace=.50)),('conservative',dict(identity=.50,add=.50,replace=.65))]:
            t=time.monotonic();out,stats=apply(e['base'],e['turns'],e['acts'],model,ths);secs=e['seconds']+e['features']+time.monotonic()-t
            print('FUSE188_RESULT',json.dumps(dict(case=e['case'],variant=variant,metrics=overlap_metrics(e['ref'],out,e['turns']),seconds=secs,speed=120/secs,details=dict(stats=stats,training=ds,thresholds=ths,featureSeconds=e['features']))),flush=True)
if __name__=='__main__':main()
