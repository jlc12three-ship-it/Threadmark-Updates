"""Recording-adaptive separation for two to four simultaneous/context voices.
After the same selected joint CTC read, compare equal residual budgets
with pair-only, all admissible voices, and multi-voice-only candidates.
Every waveform remains on the source clock. For 3+ outputs, independent
voice evidence must individually confirm the fixed dictionary identity.
"""
from pathlib import Path
import os,sys,time,json,tempfile,wave
for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[v]='2'
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/p) for p in ('engine123','engine122','engine121','engine120','engine119','engine118','engine114','prior/speech')]+[str(APP/'engine'),str(APP)]
import numpy as np
from collections import Counter
from cover177 import plan_grouped,SR
from cover_trial177 import controller
from combo_trial180 import read
from shared166 import acoustic,select
from joint_verify168 import verify
from budget169 import verify as isolated_verify
from multi_plan186 import plan_grouped as residual_plan
from isolator167 import enrollment,mask_section
from isolation170 import get_extractor
from lattice import key,mid
from local_overlap_fusion import overlap
from overlap_metrics124 import overlap_metrics
from audit185 import audit
import dict179 as adaptive
def power(x):
    return float(np.mean(np.asarray(x,dtype=np.float64)**2))+1e-12
def qualify(own,other,contrast,short):
    # Independent same-waveform cosine contrast; not probabilities.
    if own is None or other is None:return False
    margin=own-other
    if short:return own>=.38 and margin>=.10
    return (own>=.25 and margin>=.055) or (own>=.20 and margin>=.02 and contrast is not None and contrast>=5.)
def corr(a,b,m):
    if m.sum()<.08*SR:return 0.
    a=np.asarray(a[m],np.float64);b=np.asarray(b[m],np.float64);a-=a.mean();b-=b.mean()
    return abs(float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)+1e-12)))
def identify(model,z,local,labels,ids,profiles):
    from overlap124 import identity,embed
    from short_residual import residual_identity
    if len(ids)==2:
        mapping,sim=identity(model,z,local,labels,ids,profiles);method='both'
        if mapping is None:
            r=residual_identity(z,local,labels,ids,sim)
            if r is None:return {},'pairRejected'
            mapping,_=r;method='short'
        # Adaptive dictionary has already specified each output identity.
        if list(mapping)!=[0,1]:return {},'pairContradiction'
        return {i:method for i in range(2)},'pairAccepted'
    total=local.sum(axis=0);quality={}
    for i,who in enumerate(ids):
        active=local[labels.index(who)];co=active&(total>=2)
        if co.sum()<.06*SR or power(z[i,co])<1.e-8:continue
        short=active.sum()<.55*SR;wave=z[i] if short else z[i,active]
        vec=embed(model,wave)
        if vec is None:continue
        own=float(vec@profiles[who]);other=max(float(vec@v) for k,v in profiles.items() if k!=who)
        solo=active&(total==1);contrast=None
        if solo.sum()>=.12*SR:
            energies=[power(src[solo]) for src in z]
            contrast=10*np.log10(energies[i]/max(v for j,v in enumerate(energies) if j!=i))
        if qualify(own,other,contrast,short):quality[i]=own-other
    # Never admit a weaker near-copy of another verified speaker's voice.
    # Check only their genuine simultaneous activity, not the entire pad.
    keep=set(quality)
    for i in sorted(quality,key=lambda k:-quality[k]):
        if i not in keep:continue
        for j in list(keep):
            if i==j:continue
            both=local[labels.index(ids[i])]&local[labels.index(ids[j])]
            if quality[i]>=quality[j] and corr(z[i],z[j],both)>.78:keep.discard(j)
    return {i:'multi-verified' for i in keep},'multiAccepted' if keep else 'multiRejected'
def extract(audio,turns,raw,plan,model,labels,m,profiles,dictionary,noise,folder,deadline):
    from vox_trial import native_read
    stats=Counter();items=[];charge=0.;t=time.monotonic();rtf=.08
    for q in plan:
        l,r=q['l'],q['r'];ids=q['labels'];length=(r-l)/SR
        n=len({s for _,_,s in q['cores']})
        # Reserve actual native reader time, and permit the runtime to
        # finish an indivisible current transform rather than corrupt state.
        if time.monotonic()+1.+.15*(charge+n*length)+max(.05,rtf)*length>=deadline:
            stats['deadlineSkipped']+=1;continue
        if not all(s in dictionary and s in profiles for s in ids):stats['missingProfile']+=1;continue
        now=time.monotonic();z=adaptive.separate(audio[l:r],l,ids,raw,dictionary,noise,'activity')
        stats['attempted']+=1;stats['multiAttempted']+=int(len(ids)>2)
        if z is None:continue
        local=mask_section(m,l,r);verified,status=identify(model,z,local,labels,ids,profiles)
        stats[status]+=1;rtf=.5*rtf+.5*(time.monotonic()-now)/length
        if not verified:continue
        for j,method in verified.items():
            who=ids[j];cores=[(a/SR,b/SR) for a,b,s in q['cores'] if s==who]
            if not cores:continue
            src=z[j];peak=float(np.max(np.abs(src)))
            if peak<1.e-5:continue
            p=folder/('multi-'+str(len(items))+'.pcm');(src*min(8.,.5/peak)).astype('<f4').tofile(p)
            items.append(dict(path=str(p),start=l/SR,end=r/SR,speaker=who,margin=method,cores=cores))
            charge+=length;stats['multiStreams']+=int(len(ids)>2)
    while items and time.monotonic()+.85+.14*charge>=deadline:
        q=items.pop();charge-=q['end']-q['start'];stats['trimmedStreams']+=1
    return items,dict(stats,extractionSeconds=time.monotonic()-t)
def test():
    assert qualify(.55,.2,None,False)
    assert not qualify(.25,.24,None,False)
    assert qualify(.33,.30,6.,False) and not qualify(.33,.30,6.,True)
    assert qualify(.65,.4,None,True)
    a=np.zeros(120*SR,np.float32);p=np.full((12000,3),.8)
    turns=[dict(start=0.,end=5.,speaker=0),dict(start=.8,end=2.,speaker=1),dict(start=1.5,end=4.1,speaker=2)]
    plan,st=residual_plan(a,turns,[],dict(rawActivity10ms=p.tolist()),.24,False,selection='optimal',min_speakers=3,max_speakers=4)
    assert plan and all(len(q['labels'])==3 for q in plan) and st['speakerSeconds']<=28.8
    print('MULTI186_TESTS_PASS',flush=True)
def trial(case,fmt,audio,ref,cv,scv,modeldir,index):
    from overlap124 import anchors
    from vox_trial import native_read
    duration=len(audio)/SR
    with tempfile.TemporaryDirectory() as d:
        folder=Path(d);row=acoustic(fmt,folder,audio,'shared');select(row,cv,scv)
        primary=row['result'];raw=row['raw'];turns=raw['diarization'];views=row['views'];basecost=row['cost']
        def score(variant,out,seconds,detail):
            print('MULTI186_RESULT',json.dumps(dict(case=case,variant=variant,metrics=overlap_metrics(ref,out,turns),seconds=seconds,speed=duration/seconds,details=detail)),flush=True)
        score('shared-posterior',primary,basecost,row['detail'])
        cap,headroom=controller(duration,basecost);t=time.monotonic()
        chosen,ps=plan_grouped(audio,turns,primary,raw,cap,False,'optimal',views,selected_only=True);chosen.sort(key=lambda q:q['priority'])
        remaining=max(0.,headroom-(time.monotonic()-t))
        if remaining<1.5:ja,paths,done,rt=[],[[],[]],{},0.
        else:ja,paths,done,rt=read(folder,audio,chosen,turns,remaining,True)
        jcores=[(a/SR,b/SR,s) for i in done for a,b,s in chosen[i]['cores']]
        out,detail=verify(primary,paths[1],turns,[(a,b) for a,b,s in jcores],views,cv,scv,'open')
        jointcost=time.monotonic()-t;base=out
        score('joint-recall',base,basecost+jointcost,dict(detail,plan=ps,jointWindows=len(done)))
        available=max(0.,headroom-jointcost);prep=0.
        if available>=2.5:
            t=time.monotonic();labels,m,enrolled=enrollment(audio,turns,base,raw);model=get_extractor(modeldir);profiles=anchors(model,audio,labels,m,enrolled)
            dictionary,noise,training=adaptive.enroll(audio,turns,raw,labels);prep=time.monotonic()-t
        modes=[('pair-dict',True,2,2),('all-dict',False,2,4),('multi-only',False,3,4)]
        modes=modes[index%3:]+modes[:index%3]
        for mode,pair,minimum,maximum in modes:
            t=time.monotonic();deadline=t+max(0.,available-prep);out=base;detail=dict(available=available,sharedPrepSeconds=prep);wd=[];rc=[]
            if available-prep>=2.:
                estimate=max(.14,.10+.5*basecost/duration);budget=min(.36,max(0.,(available-prep-1.)/(estimate*duration)))
                plan,st=residual_plan(audio,turns,base,raw,budget,False,selection='optimal',pair_only=pair,trim_pair_context=pair,min_speakers=minimum,max_speakers=maximum)
                plan.sort(key=lambda q:q['priority'])
                detail['residualPlan']=st;detail['multiPlanned']=sum(len(q['labels'])>2 for q in plan)
                if plan and deadline-time.monotonic()>=1.4:
                    items,stats=extract(audio,turns,raw,plan,model,labels,m,profiles,dictionary,noise,folder,deadline)
                    draft=APP/'models'/('ultra-draft-u8' if fmt=='unsigned' else 'ultra-draft-lab')
                    now=time.monotonic();words,_=native_read(draft,items,folder);readtime=time.monotonic()-now
                    for w in words:
                        if key(w) and overlap(w,turns) and any(w['speaker']==q['speaker'] and any(a<=mid(w)<b for a,b in q['cores']) for q in items):
                            wd.append({k:v for k,v in w.items() if k!='margin'})
                    rc=[(a,b,q['speaker']) for q in items for a,b in q['cores']]
                    if wd:out,correction=isolated_verify(base,wd,turns,[(a,b) for a,b,s in rc],views,cv,scv);detail['isolatedFusion']=correction
                    detail['stats']=dict(stats,readSeconds=readtime,words=len(wd),streams=len(items))
            detail['headroomOverrun']=max(0.,time.monotonic()-deadline);seconds=basecost+jointcost+prep+time.monotonic()-t
            detail['diagnostic']=audit(ref,out,turns,dict(primary=primary,joint=paths[1],isolated=wd),dict(joint=jcores,isolated=rc))
            score(mode,out,seconds,detail)
if __name__=='__main__':
    test()
    if '--test' in sys.argv:raise SystemExit(0)
    from fixtures import DIR
    from meeting_fixed import prepare as fixture
    from overlap124 import embedding_model
    import maptask
    cv=json.loads((ROOT/'engine123/speaker143-cv.json').read_text());scv=json.loads((ROOT/'engine123/sequence147-cv.json').read_text());fmt=os.environ['TM_INT_FORMAT'];failed=0
    cases=[('AMI-'+n,lambda n=n,s=s:fixture(n,DIR,s,120)) for n,s in (('ES2004a',780),('ES2011a',730),('ES2009a',1130))]+[('MapTask-'+c[0],lambda c=c:maptask.prepare(c,DIR,APP/'models'/'fixture-lab')) for c in maptask.DEV]
    with tempfile.TemporaryDirectory() as d:
        modeldir=Path(d);m=embedding_model(modeldir);del m
        for i,(case,prep) in enumerate(cases):
            try:
                ref=prep()
                with wave.open(str(DIR/'meeting.wav'),'rb') as f:
                    assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,SR,2);audio=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(np.float32)/32768
                assert case not in cv[case]['trainingCases'] and case not in scv[case]['trainingCases']
                trial(case,fmt,audio,ref,cv[case],scv[case],modeldir,i)
            except Exception as e:failed+=1;print('MULTI186_FAILURE',case,type(e).__name__,str(e)[:220],flush=True);import traceback;traceback.print_exc()
    if failed:raise SystemExit(f'{failed} incomplete benchmark cases')
