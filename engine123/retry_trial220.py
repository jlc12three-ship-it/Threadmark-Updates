"""Selective gap-only retry of verified isolated speech with retained draft.
No reference enters planning or recognition. Base words and identities are
immutable. One actual paired queue, all extra work and startup charged.
"""
from pathlib import Path
import os,sys,time,json,tempfile,wave
from collections import Counter
from draft_queue211 import ROOT,APP,SR,warm_acoustic,memory
from draft_reads211 import DraftQueue, test as queue_test
from shared166 import select,equal
from pair_plan176 import plan_grouped
from isolator167 import enrollment,mask_section
from isolation170 import get_extractor
from pair_trial176 import load_model,infer,match_gain
from hybrid_trial181 import provision
from budget169 import verify
from lattice import key,mid,word_support
from local_overlap_fusion import overlap,conflict
from overlap_metrics124 import overlap_metrics
from isolated_stretch218 import prepare,restore,test as stretch_test,RATE
import numpy as np

def extract(path,model,profiles,labels,m,audio,chosen,folder):
    from overlap124 import identity
    from short_residual import residual_identity
    tick=time.monotonic();s=load_model(path);stats=Counter();items=[]
    for q in chosen:
        l,r=q['l'],q['r'];pair=q['labels'];x=audio[l:r]
        if not all(w in profiles for w in pair):stats['noProfiles']+=1;continue
        y=infer(s,x);stats['attempted']+=1;stats['sourceSamples']+=len(x)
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
            src*=min(8.,.5/peak);p=folder/('isolated-'+str(len(items))+'.pcm');src.astype('<f4').tofile(p)
            items.append(dict(path=str(p),start=l/SR,end=r/SR,speaker=who,margin=method,cores=cores))
    del s
    return items,dict(stats,extractionSeconds=time.monotonic()-tick,speakerStreams=len(items))

def retry_plan(items,normal,base,length):
    proposals=[];cap=int(min(8.,length*.07)*SR)
    for i,q in enumerate(items):
        gaps=[]
        for a,b in q['cores']:
            if not .09<=b-a<=.55:continue
            if any(w.get('speaker')==q['speaker'] and key(w) and a-.08<=mid(w)<=b+.08 for w in normal+base):continue
            if a<q['start']+.18 or b>q['end']-.18:continue
            gaps.append((a,b))
        if not gaps:continue
        cost=round(round((q['end']-q['start'])*SR)/RATE)
        if cost<=0:raise ValueError('invalid retry duration')
        density=sum(b-a for a,b in gaps)*SR/cost
        proposals.append((-density,i,cost,dict(q,cores=gaps)))
    chosen=[];reserved=0
    for _,_,cost,q in sorted(proposals):
        if reserved+cost>cap:continue
        reserved+=cost;chosen.append(q)
    return chosen,dict(proposals=len(proposals),retryStreams=len(chosen),reservedSamples=reserved,capSamples=cap)

def within(words,items,turns):
    return [{k:v for k,v in w.items() if k!='margin'} for w in words
        if key(w) and overlap(w,turns) and any(
        w.get('speaker')==q['speaker'] and any(a<=mid(w)<b for a,b in q['cores'])
        for q in items)]

def sig(w):return (w['text'],w['start'],w['end'],w.get('speaker'))
def retain_additions(base,proposed,evidence,turns):
    # Existing base words and labels never change; only exact new acoustic
    # observations accepted by fusion can survive. Reject same-token echo
    # and same-speaker collisions against the entire existing result.
    accepted={sig(w) for w in proposed};out=[dict(w) for w in base]
    for w in sorted(evidence,key=lambda w:(mid(w),w['start'],w['end'])):
        if sig(w) not in accepted or not overlap(w,turns):continue
        who=w.get('speaker')
        if who is None or word_support(w,turns).get(who,0.)<.70:continue
        if any(key(p)==key(w) and abs(mid(p)-mid(w))<=.25 for p in out):continue
        if any(p.get('speaker') in (None,who) and conflict(p,w) for p in out):continue
        out.append(dict(w))
    assert out[:len(base)]==base
    return sorted(out,key=lambda w:(w['start'],w['end'],w['speaker'] if w.get('speaker') is not None else -1)),len(out)-len(base)

def test():
    queue_test();stretch_test()
    q=dict(path='source',start=0.,end=2.,speaker=1,margin='both',cores=[(.6,.9),(1.2,1.8)])
    def w(t,a,b,s):return dict(text=t,start=a,end=b,speaker=s)
    a,stats=retry_plan([q],[],[],120)
    assert len(a)==1 and a[0]['cores']==[(.6,.9)] and stats['reservedSamples']==40000
    assert not retry_plan([q],[w('yes',.65,.75,1)],[],120)[0]
    assert not retry_plan([q],[],[w('yes',.65,.75,1)],120)[0]
    assert retry_plan([q],[],[w('yes',.65,.75,0)],120)[0]
    assert not retry_plan([q],[],[],1.)[0]
    turns=[dict(start=0.,end=2.,speaker=0),dict(start=0.,end=2.,speaker=1)]
    base=[w('okay',.4,.6,0)];new=w('yes',.65,.8,1)
    assert retain_additions(base,base+[new],[new],turns)[1]==1
    assert retain_additions(base,base+[new],[],turns)[1]==0
    assert retain_additions(base,base+[dict(new,text='okay')],[dict(new,text='okay')],turns)[1]==0
    assert retain_additions(base,[dict(base[0],speaker=1)]+[new],[new],turns)[0][0]==base[0]
    print('RETRY220_TESTS_PASS',flush=True)

def one(q,fmt,audio,cv,scv,modeldir,folder,index):
    from overlap124 import anchors
    row=warm_acoustic(q,audio);select(row,cv,scv)
    primary=row['result'];raw=row['raw'];turns=raw['diarization'];views=row['views'];t=time.monotonic()
    chosen,plan=plan_grouped(audio,turns,primary,raw,.18,False,pair_only=True,selection='optimal')
    labels,m,enrolled=enrollment(audio,turns,primary,raw);model=get_extractor(modeldir);profiles=anchors(model,audio,labels,m,enrolled)
    draft=APP/'models'/('ultra-draft-u8' if fmt=='unsigned' else 'ultra-draft-lab')
    items,stats=extract(modeldir/'noisy.onnx',model,profiles,labels,m,audio,chosen,folder)
    tick=time.monotonic();normal,_=q.draft_read(draft,items,folder);stats['normalReadSeconds']=time.monotonic()-tick
    original=within(normal,items,turns);cores=[(a,b) for z in items for a,b in z['cores']]
    base,detail=verify(primary,original,turns,cores,views,cv,scv)
    basecost=row['cost']+time.monotonic()-t
    t=time.monotonic();selected,rs=retry_plan(items,normal,base,len(audio)/SR)
    prepared,maps,es=prepare(selected,folder)
    retry,_=q.draft_read(draft,prepared,folder)
    extra=within(restore(retry,maps),selected,turns)
    rs.update(es);rs['candidateWords']=len(extra)
    nextviews=dict(views);nextviews['isolated']=dict(family='tasnet',words=original,turns=turns,cores=cores)
    target=[(a,b) for z in selected for a,b in z['cores']]
    proposed,extra_detail=verify(base,extra,turns,target,nextviews,cv,scv) if extra else (base,{})
    final,rs['added']=retain_additions(base,proposed,extra,turns)
    more=time.monotonic()-t
    # Repeat exact ordinary read after retry in first real case, as a
    # state-isolation QA check excluded from either candidate's cost.
    if index==0:
        again,_=q.draft_read(draft,items,folder)
        assert again==normal,'retry contaminated retained draft state'
        print('RETRY220_DRAFT_EXACT',flush=True)
    return row,base,final,basecost,more,dict(detail,stats=stats,plan=plan,retry=rs,retryFusion=extra_detail)

def main():
    test()
    if '--test' in sys.argv:return
    from fixtures import DIR
    from meeting_fixed import prepare as fixture
    from overlap124 import embedding_model
    import maptask
    cv=json.loads((ROOT/'engine123/speaker143-cv.json').read_text());scv=json.loads((ROOT/'engine123/sequence147-cv.json').read_text());fmt=os.environ['TM_INT_FORMAT']
    cases=[('AMI-'+n,lambda n=n,s=s:fixture(n,DIR,s,120)) for n,s in (('ES2004a',780),('ES2011a',730),('ES2009a',1130))]+[('MapTask-'+c[0],lambda c=c:maptask.prepare(c,DIR,APP/'models'/'fixture-lab')) for c in maptask.DEV]
    rows=[];total=extra=0.
    with tempfile.TemporaryDirectory() as m, tempfile.TemporaryDirectory() as d:
        modeldir=Path(m);provision(modeldir);p=embedding_model(modeldir);del p
        folder=Path(d);q=DraftQueue(fmt,folder,True)
        try:
            for i,(case,prep) in enumerate(cases):
                ref=prep()
                with wave.open(str(DIR/'meeting.wav'),'rb') as f:
                    assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,SR,2);audio=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(np.float32)/32768
                assert case not in cv[case]['trainingCases'] and case not in scv[case]['trainingCases']
                with tempfile.TemporaryDirectory(dir=folder) as c:
                    r=one(q,fmt,audio,cv[case],scv[case],modeldir,Path(c),i)
                if i==0:first=(case,audio,r)
                row,base,final,cost,more,detail=r;total+=cost;extra+=more
                for mode,out,seconds in [('normal',base,cost),('gap-retry',final,cost+more)]:
                    rows.append(dict(case=case,variant=mode,metrics=overlap_metrics(ref,out,row['raw']['diarization']),seconds=seconds,speed=len(audio)/SR/seconds,details=detail))
            case,audio,previous=first
            with tempfile.TemporaryDirectory(dir=folder) as c:again=one(q,fmt,audio,cv[case],scv[case],modeldir,Path(c),len(cases))
            equal(previous[0],again[0]);assert previous[1:3]==again[1:3],'queue state contamination'
            print('RETRY220_QUEUE_EXACT',flush=True)
        finally:close=q.close()
        for name,cost in [('normal',total),('gap-retry',total+extra)]:
            cost+=q.startup+close
            print('RETRY220_QUEUE',json.dumps(dict(variant=name,seconds=cost,speed=720/cost,retrySeconds=extra)),flush=True)
    for row in rows:print('RETRY220_RESULT',json.dumps(row),flush=True)
if __name__=='__main__':main()
