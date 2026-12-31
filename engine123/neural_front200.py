"""Paired one-read speaker-conditioned ASR with verified neural front-end.
Use same window, timestamps, target mask and model for both routes.
No references inform separation or decoding. Standalone research only.
"""
from pathlib import Path
import os,sys,time,json,tempfile,wave
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/p) for p in ('engine123','engine122','engine121','engine120','engine119','engine118','engine114','prior/speech')]+[str(APP/'engine'),str(APP)]
import numpy as np
from collections import Counter
from cover177 import plan_grouped,SR
from select_trial173 import targets
from front_trial187 import read,blend,test as front_test
from shared166 import acoustic,select
from joint_verify168 import verify
from pair_trial176 import load_model,infer,match_gain
from hybrid_trial181 import provision
from isolator167 import enrollment,mask_section
from isolation170 import get_extractor
from overlap_metrics124 import overlap_metrics
from audit185 import audit
from short_residual import residual_identity

def prepare(audio,turns,raw,primary,chosen,modeldir):
    t=time.monotonic();stats=Counter();enhanced={}
    # Blind two-source separator is never used for a 3+ voice window.
    eligible=[(i,q) for i,q in enumerate(chosen) if len(q['labels'])==2]
    stats['multiSkipped']=len(chosen)-len(eligible)
    if not eligible:return enhanced,dict(stats,seconds=0.)
    from overlap124 import anchors,identity
    labels,m,enrolled=enrollment(audio,turns,primary,raw)
    model=get_extractor(modeldir);profiles=anchors(model,audio,labels,m,enrolled)
    if not profiles:return enhanced,dict(stats,seconds=time.monotonic()-t)
    s=load_model(modeldir/'noisy.onnx')
    for i,q in eligible:
        l,r=q['l'],q['r'];pair=q['labels'];x=audio[l:r]
        if not all(w in profiles for w in pair):stats['missingProfile']+=1;continue
        stats['attempted']+=1
        z=match_gain(x,infer(s,x))
        if z is None:stats['gainRejected']+=1;continue
        local=mask_section(m,l,r)
        mapping,sim=identity(model,z,local,labels,pair,profiles)
        if mapping is None:
            short=residual_identity(z,local,labels,pair,sim)
            if short is None:stats['identityRejected']+=1;continue
            mapping,_=short;stats['shortRescued']+=1
        assert sorted(mapping)==[0,1]
        for j,who in enumerate(pair):
            if who not in targets(q):continue
            # Keep exact original context. Independent verified source
            # modifies only real pair co-activity inside this window.
            enhanced[(i,who)]=(z[mapping[j]].copy(),local,labels)
            stats['verifiedTargets']+=1
        stats['acceptedWindows']+=1
    del s
    return enhanced,dict(stats,seconds=time.monotonic()-t)

def test():
    front_test()
    x=np.ones(SR,np.float32)*.1;y=x*.5
    m=np.array([np.ones(SR,bool),np.arange(SR)>SR//2])
    out,sec=blend(x,y,m,[0,1],0,.60)
    assert sec>0 and np.array_equal(out[:SR//2+1],x[:SR//2+1]) and len(out)==len(x)
    fake=[dict(labels=[0,1,2])]
    e,s=prepare(x,[],{},[],fake,None)
    assert not e and s['multiSkipped']==1
    print('NEURAL200_TESTS_PASS',flush=True)

def trial(case,fmt,audio,ref,cv,scv,modeldir,index):
    duration=len(audio)/SR
    with tempfile.TemporaryDirectory() as d:
        folder=Path(d);row=acoustic(fmt,folder,audio,'shared');select(row,cv,scv)
        primary=row['result'];raw=row['raw'];turns=raw['diarization'];views=row['views'];basecost=row['cost']
        def score(variant,out,seconds,detail):
            print('NEURAL200_RESULT',json.dumps(dict(case=case,variant=variant,metrics=overlap_metrics(ref,out,turns),seconds=seconds,speed=duration/seconds,details=detail)),flush=True)
        score('shared-posterior',primary,basecost,row['detail'])
        t=time.monotonic()
        chosen,ps=plan_grouped(audio,turns,primary,raw,.30,False,'optimal',views,selected_only=True)
        planning=time.monotonic()-t
        enhanced,prep=prepare(audio,turns,raw,primary,chosen,modeldir)
        routes=[('original',0.),('neural',.60)];routes=routes[::-1] if index%2 else routes
        cache={}
        for name,alpha in routes:
            # Same actual read when no audio changed; charge measured
            # runtime independently, not zero reused benchmark read.
            cachekey=alpha if enhanced else 0.
            if cachekey not in cache:cache[cachekey]=read(folder,audio,chosen,turns,enhanced,alpha)
            ja,paths,done,rt,n,sec=cache[cachekey]
            assert len(done)==len(chosen)
            cores=[(a/SR,b/SR,s) for i in done for a,b,s in chosen[i]['cores']]
            for policy,words in [('greedy-confidence',ja),('recall-open',paths[1])]:
                t=time.monotonic();out,detail=verify(primary,words,turns,[(a,b) for a,b,s in cores],views,cv,scv,'confidence' if policy=='greedy-confidence' else 'open')
                seconds=basecost+planning+rt+(prep['seconds'] if alpha else 0.)+time.monotonic()-t
                diag=audit(ref,out,turns,dict(primary=primary,joint=words),dict(joint=cores))
                score(name+'-'+policy,out,seconds,dict(detail,plan=ps,enhancement=prep if alpha else {},enhancedTargets=n,enhancedSeconds=sec,jointReadSeconds=rt,selectedWords=len(words),diagnostic=diag))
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
            except Exception as e:failed+=1;print('NEURAL200_FAILURE',case,type(e).__name__,str(e)[:220],flush=True);import traceback;traceback.print_exc()
    if failed:raise SystemExit(f'{failed} incomplete benchmark cases')
