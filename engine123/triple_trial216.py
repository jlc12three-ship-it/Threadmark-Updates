"""Actual natural mixed mono comparison for genuine three-voice cores.
Same fixed speaker-sample budget, same recording-local profiles/dictionaries,
actual dictionary baseline vs bounded verified successive cancellation then
noise-trained ConvTasNet on remaining two voices. No reference in inference.
"""
from pathlib import Path
import os,sys,time,json,tempfile,wave
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/p) for p in ('engine123','engine122','engine121','engine120','engine119','engine118','engine114','prior/speech')]+[str(APP/'engine'),str(APP)]
import numpy as np
from collections import Counter
from packed_target_plan import SR
from shared166 import acoustic,select
from triple_plan216 import plan_grouped,test as planner_test
from isolator167 import enrollment,mask_section
from isolation170 import get_extractor
from multi_trial186 import identify
from pair_trial176 import load_model,infer,match_gain
from hybrid_trial181 import provision
from peel216 import peel,test as peel_test
from budget169 import verify
from lattice import key,mid
from local_overlap_fusion import overlap
from overlap_metrics124 import overlap_metrics
import dict179 as adaptive

def cascade(x,z,verified,local,labels,ids,profiles,model,separator,stats):
    from overlap124 import identity
    from short_residual import residual_identity
    # Rank candidate anchor by measured pure native voice support, not by
    # reference or downstream transcription outcome. Try one verified peel.
    options=[]
    for i in verified:
        y=peel(x,z,local,labels,ids,i)
        if y is not None:
            count=local.sum(axis=0);solo=local[labels.index(ids[i])]&(count==1)
            options.append((int(solo.sum()),i,y))
    if not options:stats['peelNoAnchor']+=1;return z,verified
    _,anchor,(_,residual,gain)=max(options,key=lambda q:(q[0],-q[1]));stats['peelAttempted']+=1;stats['peelGainSum']+=gain
    remaining=[i for i in range(3) if i!=anchor];pair=[ids[i] for i in remaining]
    y=match_gain(residual,infer(separator,residual))
    if y is None:stats['residualGainRejected']+=1;return z,verified
    mapping,sim=identity(model,y,local,labels,pair,profiles)
    if mapping is None:
        rescue=residual_identity(y,local,labels,pair,sim)
        if rescue is not None:mapping,_=rescue
    if mapping is None or sorted(mapping)!=[0,1]:stats['residualPairRejected']+=1;return z,verified
    candidate=z.copy()
    for i,j in enumerate(remaining):candidate[j]=y[mapping[i]]
    # Preserve and re-verify the original first source. Both alternative
    # residual voices must independently beat all other identity profiles.
    check,_=identify(model,candidate,local,labels,ids,profiles)
    if not all(i in check for i in range(3)):stats['cascadeIdentityRejected']+=1;return z,verified
    stats['cascadeAccepted']+=1
    return candidate,check

def route(mode,case,audio,turns,raw,plan,model,profiles,labels,m,dictionary,noise,modeldir,folder,draft):
    from vox_trial import native_read
    t=time.monotonic();stats=Counter();items=[];separator=load_model(modeldir/'noisy.onnx') if mode=='cascade' and plan else None
    for q in plan:
        l,r=q['l'],q['r'];ids=q['labels'];assert len(ids)==3
        if not all(s in dictionary and s in profiles for s in ids):stats['missingProfile']+=1;continue
        x=audio[l:r];local=mask_section(m,l,r)
        if (local.sum(axis=0)>=3).sum()<.08*SR:stats['notTrueTriple']+=1;continue
        z=adaptive.separate(x,l,ids,raw,dictionary,noise,'activity');stats['attempted']+=1
        if z is None:stats['dictionaryFailed']+=1;continue
        verified,status=identify(model,z,local,labels,ids,profiles);stats[status]+=1
        if mode=='cascade' and verified:z,verified=cascade(x,z,verified,local,labels,ids,profiles,model,separator,stats)
        for j,method in verified.items():
            who=ids[j];cores=[(a/SR,b/SR) for a,b,s in q['cores'] if s==who]
            if not cores:continue
            src=z[j];peak=float(np.max(np.abs(src)))
            if peak<1.e-5:continue
            p=folder/(mode+'-'+str(len(items))+'.pcm');(src*min(8.,.5/peak)).astype('<f4').tofile(p)
            items.append(dict(path=str(p),start=l/SR,end=r/SR,speaker=who,margin=method,cores=cores))
    del separator;extraction=time.monotonic()-t;t=time.monotonic();words,_=native_read(draft,items,folder);readtime=time.monotonic()-t
    out=[{k:v for k,v in w.items() if k!='margin'} for w in words if key(w) and overlap(w,turns) and any(w['speaker']==q['speaker'] and any(a<=mid(w)<b for a,b in q['cores']) for q in items)]
    return out,[(a,b) for q in items for a,b in q['cores']],dict(stats,extractionSeconds=extraction,readSeconds=readtime,streams=len(items),selectedWords=len(out))

def test():
    planner_test();peel_test();adaptive.test();print('TRIPLE216_TESTS_PASS',flush=True)

def trial(case,fmt,audio,ref,cv,scv,modeldir,index):
    from overlap124 import anchors
    duration=len(audio)/SR
    with tempfile.TemporaryDirectory() as d:
        folder=Path(d);row=acoustic(fmt,folder,audio,'shared');select(row,cv,scv)
        primary=row['result'];raw=row['raw'];turns=raw['diarization'];views=row['views'];basecost=row['cost']
        def score(variant,out,seconds,detail):
            print('TRIPLE216_RESULT',json.dumps(dict(case=case,variant=variant,metrics=overlap_metrics(ref,out,turns),seconds=seconds,speed=duration/seconds,details=detail)),flush=True)
        score('shared-posterior',primary,basecost,row['detail'])
        # Fixed bounded diagnostic budget to ensure enough genuine triple
        # trials on slower runners. NOT a 5x desktop performance claim.
        t=time.monotonic();plan,ps=plan_grouped(audio,turns,primary,raw,.30,False,selection='optimal',min_speakers=3,max_speakers=3,triple_only=True)
        if plan:
            labels,m,enrolled=enrollment(audio,turns,primary,raw);model=get_extractor(modeldir);profiles=anchors(model,audio,labels,m,enrolled);dictionary,noise,_=adaptive.enroll(audio,turns,raw,labels)
        common=time.monotonic()-t;draft=APP/'models'/('ultra-draft-u8' if fmt=='unsigned' else 'ultra-draft-lab')
        modes=['dictionary','cascade'];modes=modes[::-1] if index%2 else modes
        for mode in modes:
            t=time.monotonic();words,cores,stats=route(mode,case,audio,turns,raw,plan,model,profiles,labels,m,dictionary,noise,modeldir,folder,draft) if plan else ([],[],dict(attempted=0,streams=0,selectedWords=0))
            out,detail=verify(primary,words,turns,cores,views,cv,scv) if words else (primary,{})
            score(mode,out,basecost+common+(time.monotonic()-t),dict(detail,stats=stats,plan=ps,profileSeconds=common))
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
        modeldir=Path(d);provision(modeldir);first=embedding_model(modeldir);del first
        for i,(case,prep) in enumerate(cases):
            try:
                ref=prep()
                with wave.open(str(DIR/'meeting.wav'),'rb') as f:
                    assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,SR,2);audio=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(np.float32)/32768
                assert case not in cv[case]['trainingCases'] and case not in scv[case]['trainingCases']
                trial(case,fmt,audio,ref,cv[case],scv[case],modeldir,i)
            except Exception as e:failed+=1;print('TRIPLE216_FAILURE',case,type(e).__name__,str(e)[:220],flush=True);import traceback;traceback.print_exc()
    if failed:raise SystemExit(f'{failed} incomplete benchmark cases')
