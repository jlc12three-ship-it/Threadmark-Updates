"""Two complementary acoustic routes within one measured recording budget.
The joint conditioned model runs first. A verified noise-trained separator
can use only residual, diarized, two-speaker windows; no reference guides
the selection. Every actual inference, enrollment and verification charged.
"""
from pathlib import Path
import os,sys,time,json,tempfile,wave
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/p) for p in ('engine123','engine122','engine121','engine120','engine119','engine118','engine114','prior/speech')]+[str(APP/'engine'),str(APP)]
import numpy as np
from collections import Counter
from cover177 import plan_grouped,test as planner_test,SR
from cover_trial177 import controller
from select_trial173 import targets
from combo_trial180 import read
from centered193 import transform
from posterior158 import checked
from audit185 import audit
from shared166 import acoustic,select
from joint_verify168 import verify
from budget169 import verify as isolated_verify
from pair_plan176 import plan_grouped as pair_plan
from pair_trial176 import load_model,infer,match_gain,MODELS
from isolator167 import enrollment,mask_section
from isolation170 import get_extractor
from lattice import key,mid
from local_overlap_fusion import overlap
from overlap_metrics124 import overlap_metrics
import hashlib,urllib.request
def provision(folder):
    repo,rev,name,size,digest=MODELS['noisy'];dst=folder/'noisy.onnx';h=hashlib.sha256();n=0
    with urllib.request.urlopen(f'https://huggingface.co/{repo}/resolve/{rev}/{name}',timeout=120) as r,dst.open('wb') as f:
        while chunk:=r.read(1024*1024):
            n+=len(chunk)
            if n>size:raise ValueError('unexpected model size')
            h.update(chunk);f.write(chunk)
    assert n==size and h.hexdigest()==digest
    print('HYBRID181_MODEL_VERIFIED',n,flush=True)
def run_route(name,path,model,profiles,labels,m,audio,turns,chosen,folder,draft,deadline):
    from overlap124 import identity
    from short_residual import residual_identity
    from vox_trial import native_read
    tick=time.monotonic();s=load_model(path);stats=Counter();items=[];decodecharge=0.;rtf=.18
    for q in chosen:
        l,r=q['l'],q['r'];pair=q['labels'];x=audio[l:r]
        sec=(r-l)/SR;newstreams=len({who for _,_,who in q['cores']})
        # Reserve one native reader initialization and actual queued audio
        # cost before admitting more isolation work. Not a hard guarantee.
        if time.monotonic()+1.0+.16*(decodecharge+newstreams*sec)+max(.12,rtf)*sec+.12>=deadline:
            stats['deadlineSkipped']+=1;continue
        begin=time.monotonic()
        if not all(w in profiles for w in pair):stats['noProfiles']+=1;continue
        y=infer(s,x);stats['attempted']+=1;stats['sourceSamples']+=len(x)
        rtf=.5*rtf+.5*(time.monotonic()-begin)/sec
        z=match_gain(x,y)
        if z is None:stats['gainRejected']+=1;continue
        local=mask_section(m,l,r);mapping,sim=identity(model,z,local,labels,pair,profiles);method='both'
        if mapping is None:
            rescue=residual_identity(z,local,labels,pair,sim)
            if rescue is None:stats['identityRejected']+=1;continue
            mapping,_=rescue;method='short'
        assert sorted(mapping)==[0,1]
        stats['accepted']+=1;stats['rescued']+=int(method=='short')
        for index,who in enumerate(pair):
            cores=[(a/SR,b/SR) for a,b,w in q['cores'] if w==who]
            if not cores:continue
            src=z[mapping[index]].copy();peak=float(np.max(np.abs(src)))
            if peak<1.e-5:stats['silent']+=1;continue
            src*=min(8.,.5/peak);p=folder/(name+'-'+str(len(items))+'.pcm');src.astype('<f4').tofile(p)
            decodecharge+=sec
            items.append(dict(path=str(p),start=l/SR,end=r/SR,speaker=who,margin=method,cores=cores))
    del s;extraction=time.monotonic()-tick
    if time.monotonic()+.75+.12*decodecharge>=deadline:
        stats['cancelledStreams']=len(items);items=[]
    t=time.monotonic();words,_=native_read(draft,items,folder);decode=time.monotonic()-t
    out=[]
    for w in words:
        if not key(w) or not overlap(w,turns):continue
        if any(w['speaker']==q['speaker'] and any(a<=mid(w)<b for a,b in q['cores']) for q in items):
            out.append({k:v for k,v in w.items() if k!='margin'})
    return out,[(a,b) for q in items for a,b in q['cores']],dict(stats,extractionSeconds=extraction,readSeconds=decode,selectedWords=len(out),speakerStreams=len(items))

def test():
    planner_test()
    assert controller(120,14.)[0]==.50
    assert .68*controller(120,14.)[1]<controller(120,14.)[1]
    from pair_trial176 import test as pair_test
    pair_test()
    p=np.ones((16,2))*.8;q=dict(l=0,r=2560,labels=[0,1],cores=[(0,2560,0)],rows=[[.8,.8],[.8,.8]])
    c=transform([q],[dict(start=0.,end=.16,speaker=0),dict(start=0.,end=.16,speaker=1)],p,'centered')[0]
    assert np.allclose(c['rows'],[[.4,.8],[.4,.8]]) and c['cores']==q['cores']
    assert q['rows']==[[.8,.8],[.8,.8]]
    print('COMB193_TESTS_PASS',flush=True)
def trial(case,fmt,audio,ref,cv,scv,modeldir,index):
    from overlap124 import anchors
    duration=len(audio)/SR
    with tempfile.TemporaryDirectory() as d:
        folder=Path(d);row=acoustic(fmt,folder,audio,'shared');select(row,cv,scv)
        primary=row['result'];raw=row['raw'];turns=raw['diarization'];views=row['views'];basecost=row['cost']
        def score(variant,out,seconds,detail):
            print('COMB193_RESULT',json.dumps(dict(case=case,variant=variant,metrics=overlap_metrics(ref,out,turns),seconds=seconds,speed=duration/seconds,details=detail)),flush=True)
        score('shared-posterior',primary,basecost,row['detail'])
        cap,headroom=controller(duration,basecost)
        routes=['raw-greedy','centered-greedy','centered-recall'];routes=routes[index%3:]+routes[:index%3]
        for mode in routes:
            t=time.monotonic();deadline=t+headroom
            chosen,stats=plan_grouped(audio,turns,primary,raw,cap,False,'optimal',views,selected_only=True);chosen.sort(key=lambda q:q['priority'])
            if mode.startswith('centered'):chosen=transform(chosen,turns,checked(raw,len(audio),turns),'centered')
            remaining=max(0.,headroom-(time.monotonic()-t))
            if remaining<1.5:ja,paths,done,rt=[],[[],[]],{},0.
            else:ja,paths,done,rt=read(folder,audio,chosen,turns,remaining,True)
            words=paths[1] if mode.endswith('recall') else ja
            jcore_ids=[(a/SR,b/SR,s) for i in done for a,b,s in chosen[i]['cores']]
            jcores=[(a,b) for a,b,s in jcore_ids]
            out,detail=verify(primary,words,turns,jcores,views,cv,scv,'open' if mode.endswith('recall') else 'confidence')
            jointcost=time.monotonic()-t
            detail=dict(detail,plan=stats,jointWindows=len(done),jointCandidateWords=len(words),jointSeconds=jointcost,initialHeadroom=headroom,remainingBeforeResidual=max(0.,deadline-time.monotonic()))
            score(mode+'-joint',out,basecost+jointcost,detail)
            if deadline-time.monotonic()>=2.5:
                now=time.monotonic()
                # At most 18% additional speaker time; target the *new*
                # missing words after automatic joint recovery. Never use
                # same reference as planning, never reprocess full audio.
                budget=min(.18,max(0.,(deadline-now-1.4)/(.30*duration)))
                plan,ps=pair_plan(audio,turns,out,raw,budget,False,selection='optimal',pair_only=True)
                plan.sort(key=lambda q:q['priority'])
                detail['residualPlan']=ps
                if plan and deadline-time.monotonic()>=2.2:
                    labels,m,enrolled=enrollment(audio,turns,out,raw)
                    model=get_extractor(modeldir);profiles=anchors(model,audio,labels,m,enrolled)
                    draft=APP/'models'/('ultra-draft-u8' if fmt=='unsigned' else 'ultra-draft-lab')
                    if deadline-time.monotonic()>=1.5:
                        wd,cores,si=run_route('noisy',modeldir/'noisy.onnx',model,profiles,labels,m,audio,turns,plan,folder,draft,deadline)
                        correction={}
                        if wd:out,correction=isolated_verify(out,wd,turns,cores,views,cv,scv)
                        detail.update(residual=si,isolatedFusion=correction)
                detail['residualSeconds']=time.monotonic()-now
            detail['headroomOverrun']=max(0.,time.monotonic()-deadline)
            score(mode+'-tail',out,basecost+time.monotonic()-t,detail)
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
        modeldir=Path(d);provision(modeldir);m=embedding_model(modeldir);del m
        for i,(case,prep) in enumerate(cases):
            try:
                ref=prep()
                with wave.open(str(DIR/'meeting.wav'),'rb') as f:
                    assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,SR,2);audio=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(np.float32)/32768
                assert case not in cv[case]['trainingCases'] and case not in scv[case]['trainingCases']
                trial(case,fmt,audio,ref,cv[case],scv[case],modeldir,i)
            except Exception as e:failed+=1;print('COMB193_FAILURE',case,type(e).__name__,str(e)[:220],flush=True);import traceback;traceback.print_exc()
    if failed:raise SystemExit(f'{failed} incomplete benchmark cases')

