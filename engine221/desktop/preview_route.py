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
from staggered214 import staggered,test as staggered_test
from draft_queue211 import warm_acoustic
from draft_reads211 import DraftQueue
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

def recognise_staggered(queue,fmt,audio,cv,scv,modeldir,folder,notice):
    from overlap124 import anchors
    duration=len(audio)/SR
    row=warm_acoustic(queue,audio);select(row,cv,scv)
    notice('overlap',70,'Checking targeted overlapping speech')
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
    return enhanced,turns,dict(detail,repeatRecovery=repeat)
