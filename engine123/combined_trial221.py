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
from select_trial173 import read,targets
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
from staggered214 import staggered,test as staggered_test
from draft_queue211 import warm_acoustic
from draft_reads211 import DraftQueue
from retry_trial220 import retry_plan,within,retain_additions,test as retry_test
from isolated_stretch218 import prepare as stretch_prepare,restore as stretch_restore
from shared166 import equal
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
def run_route(name,path,model,profiles,labels,m,audio,turns,chosen,folder,draft,deadline,reader):
    from overlap124 import identity
    from short_residual import residual_identity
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
    t=time.monotonic();words,_=reader(draft,items,folder);decode=time.monotonic()-t
    out=[]
    for w in words:
        if not key(w) or not overlap(w,turns):continue
        if any(w['speaker']==q['speaker'] and any(a<=mid(w)<b for a,b in q['cores']) for q in items):
            out.append({k:v for k,v in w.items() if k!='margin'})
    return out,[(a,b) for q in items for a,b in q['cores']],dict(stats,extractionSeconds=extraction,readSeconds=decode,selectedWords=len(out),speakerStreams=len(items)),items,words

def test():
    planner_test();staggered_test();retry_test()
    assert controller(120,14.)[0]==.50
    assert .68*controller(120,14.)[1]<controller(120,14.)[1]
    from pair_trial176 import test as pair_test
    pair_test()
    print('COMBINED221_TESTS_PASS',flush=True)
def trial(queue,case,fmt,audio,ref,cv,scv,modeldir,folder,index):
    from overlap124 import anchors
    duration=len(audio)/SR
    row=warm_acoustic(queue,audio);select(row,cv,scv)
    primary=row['result'];raw=row['raw'];turns=raw['diarization'];views=row['views'];basecost=row['cost']
    cap,headroom=controller(duration,basecost)
    t=time.monotonic();deadline=t+headroom
    chosen,stats=plan_grouped(audio,turns,primary,raw,cap,False,'optimal',views,selected_only=True);chosen.sort(key=lambda q:q['priority'])
    remaining=max(0.,headroom-(time.monotonic()-t))
    if remaining<1.5:ja,done,rt=[],{},0.
    else:ja,done,rt=read(folder,audio,chosen,turns,remaining,True)
    jcores=[(a/SR,b/SR) for i in done for a,b,_ in chosen[i]['cores']]
    out,detail=verify(primary,ja,turns,jcores,views,cv,scv,'confidence')
    av=dict(views);av['joint']=dict(family='conditioned',words=ja,turns=turns,cores=jcores)
    detail=dict(detail,plan=stats,jointWindows=len(done),jointCandidateWords=len(ja),jointSeconds=time.monotonic()-t,initialHeadroom=headroom)
    items=[];normal=[];draft=APP/'models'/('ultra-draft-u8' if fmt=='unsigned' else 'ultra-draft-lab')
    if deadline-time.monotonic()>=2.5:
        now=time.monotonic()
        budget=min(.18,max(0.,(deadline-now-1.4)/(.30*duration)))
        plan,ps=pair_plan(audio,turns,out,raw,budget,False,selection='optimal',pair_only=True)
        plan.sort(key=lambda q:q['priority']);detail['residualPlan']=ps
        if plan and deadline-time.monotonic()>=2.2:
            labels,m,enrolled=enrollment(audio,turns,out,raw)
            model=get_extractor(modeldir);profiles=anchors(model,audio,labels,m,enrolled)
            if deadline-time.monotonic()>=1.5:
                wd,cores,si,items,normal=run_route('noisy',modeldir/'noisy.onnx',model,profiles,labels,m,audio,turns,plan,folder,draft,deadline,queue.draft_read)
                correction={}
                if wd:out,correction=isolated_verify(out,wd,turns,cores,views,cv,scv)
                detail.update(residual=si,isolatedFusion=correction)
                av['isolated']=dict(family='tasnet',words=wd,turns=turns,cores=cores)
        detail['residualSeconds']=time.monotonic()-now
    cost=basecost+time.monotonic()-t
    t=time.monotonic();enhanced,repeat=staggered(out,turns,av);repeat_time=time.monotonic()-t
    t=time.monotonic()
    # Reserve conservative real-time estimate for only new gap reads.
    # Measured 22.0 cost ~.068 wall/source second; charge .12 plus .25.
    available=max(0.,deadline-t)
    effective_length=min(duration,max(0.,(available-.25)/.12/.07))
    selected,rs=retry_plan(items,normal,enhanced,effective_length)
    proposed=enhanced;extra=[]
    if selected:
        prepared,maps,es=stretch_prepare(selected,folder)
        retry,_=queue.draft_read(draft,prepared,folder)
        extra=within(stretch_restore(retry,maps),selected,turns);rs.update(es)
        target=[(a,b) for z in selected for a,b in z['cores']]
        if extra:proposed,_=isolated_verify(enhanced,extra,turns,target,av,cv,scv)
    final,rs['added']=retain_additions(enhanced,proposed,extra,turns)
    retry_time=time.monotonic()-t;rs['candidateWords']=len(extra);rs['availableSeconds']=available
    if index==0 and items:
        again,_=queue.draft_read(draft,items,folder)
        assert again==normal,'retained draft output changed'
        print('COMBINED221_DRAFT_EXACT',flush=True)
    # Freeze all actual hypotheses before reference scoring. Worker QA
    # time is excluded from both paths, not any candidate inference.
    detail.update(repeatRecovery=repeat,repeatSeconds=repeat_time,retry=rs,retrySeconds=retry_time,headroomOverrun=max(0.,cost+repeat_time+retry_time-duration/5.25))
    rows=[]
    for name,words,seconds in [('shared-posterior',primary,basecost),('warm-tail',out,cost),('staggered-tail',enhanced,cost+repeat_time),('combined-tail',final,cost+repeat_time+retry_time)]:
        rows.append(dict(case=case,variant=name,metrics=overlap_metrics(ref,words,turns),seconds=seconds,speed=duration/seconds,details=detail))
    return row,rows
def main():
    test()
    if '--test' in sys.argv:return
    from fixtures import DIR
    from meeting_fixed import prepare as fixture
    from overlap124 import embedding_model
    import maptask
    cv=json.loads((ROOT/'engine123/speaker143-cv.json').read_text());scv=json.loads((ROOT/'engine123/sequence147-cv.json').read_text());fmt=os.environ['TM_INT_FORMAT']
    cases=[('AMI-'+n,lambda n=n,s=s:fixture(n,DIR,s,120)) for n,s in (('ES2004a',780),('ES2011a',730),('ES2009a',1130))]+[('MapTask-'+c[0],lambda c=c:maptask.prepare(c,DIR,APP/'models'/'fixture-lab')) for c in maptask.DEV]
    with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as c:
        modeldir=Path(d);provision(modeldir);m=embedding_model(modeldir);del m
        root=Path(c);queue=DraftQueue(fmt,root,True);rows=[]
        try:
            for i,(case,prep) in enumerate(cases):
                ref=prep()
                with wave.open(str(DIR/'meeting.wav'),'rb') as f:
                    assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,SR,2);audio=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(np.float32)/32768
                assert case not in cv[case]['trainingCases'] and case not in scv[case]['trainingCases']
                with tempfile.TemporaryDirectory(dir=root) as work:
                    row,results=trial(queue,case,fmt,audio,ref,cv[case],scv[case],modeldir,Path(work),i)
                if i==0:first=case,audio,row
                rows.extend(results)
            case,audio,row=first
            again=warm_acoustic(queue,audio);select(again,cv[case],scv[case]);equal(row,again)
            print('COMBINED221_NATIVE_EXACT',flush=True)
        finally:closed=queue.close()
        for variant in ('shared-posterior','warm-tail','staggered-tail','combined-tail'):
            seconds=queue.startup+closed+sum(r['seconds'] for r in rows if r['variant']==variant)
            print('COMBINED221_QUEUE',json.dumps(dict(variant=variant,seconds=seconds,speed=720/seconds)),flush=True)
        for r in rows:print('COMBINED221_RESULT',json.dumps(r),flush=True)
if __name__=='__main__':main()
