"""Paired baseline vs independently reverified temporal source permutation
rescue, only for originally rejected actual separated source pairs.
Guard uncertain boundaries and preserve all accepted baseline hypotheses."""

from pathlib import Path
import os,sys,time,json,tempfile,wave,hashlib,urllib.request
from collections import Counter
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/p) for p in ('engine123','engine122','engine121','engine120','engine119','engine118','engine114','prior/speech')]+[str(APP/'engine'),str(APP)]
import numpy as np
from pair_plan176 import plan_grouped
from packed_target_plan import SR
from shared166 import acoustic,select as primary_select
from isolator167 import enrollment,mask_section
from isolation170 import get_extractor
from pair_trial176 import load_model,infer,match_gain,test as pair_test
from hybrid_trial181 import provision as provision_noisy
from budget169 import verify
from lattice import key,mid
from local_overlap_fusion import overlap
from overlap_metrics124 import overlap_metrics
from temporal202b import rescue as temporal_rescue,safe_cores,safe_word,test as temporal_test
def run_route(name,path,model,profiles,labels,m,audio,turns,chosen,folder,draft,raw,mode):
    from overlap124 import identity,embed
    from short_residual import residual_identity
    from vox_trial import native_read
    tick=time.monotonic();s=load_model(path);stats=Counter();items=[]
    for q in chosen:
        l,r=q['l'],q['r'];pair=q['labels'];x=audio[l:r]
        if not all(w in profiles for w in pair):stats['noProfiles']+=1;continue
        y=infer(s,x);stats['attempted']+=1;stats['sourceSamples']+=len(x)
        z=match_gain(x,y)
        if z is None:stats['gainRejected']+=1;continue
        local=mask_section(m,l,r);mapping,sim=identity(model,z,local,labels,pair,profiles);method='both';switches=[]
        if mapping is None:
            short=residual_identity(z,local,labels,pair,sim)
            if short is not None:mapping,_=short;method='short'
            elif mode=='temporal':
                stats['temporalAttempted']+=1
                alternate=temporal_rescue(z,local,labels,pair,profiles,lambda v:embed(model,v))
                if alternate is not None:
                    restored,indices=alternate;stats['switchProposed']+=len(indices)
                    check,similarity=identity(model,restored,local,labels,pair,profiles)
                    if check is None:
                        check_short=residual_identity(restored,local,labels,pair,similarity)
                        if check_short is not None:check,_=check_short
                    if check is not None and list(check)==[0,1]:
                        mapping=check;method='temporal';z=restored
                        switches=[(l+i)/SR for i in indices];stats['switchVerified']+=len(switches)
                if mapping is None:stats['identityRejected']+=1;continue
                stats['temporalRescued']+=1
            else:stats['identityRejected']+=1;continue
        assert sorted(mapping)==[0,1]
        stats['accepted']+=1;stats['rescued']+=int(method=='short')
        for index,who in enumerate(pair):
            cores=[(a/SR,b/SR) for a,b,w in q['cores'] if w==who]
            if switches:cores=safe_cores(cores,switches)
            if not cores:continue
            src=z[mapping[index]].copy();peak=float(np.max(np.abs(src)))
            if peak<1.e-5:stats['silent']+=1;continue
            src*=min(8.,.5/peak);p=folder/(name+'-'+str(len(items))+'.pcm');src.astype('<f4').tofile(p)
            items.append(dict(path=str(p),start=l/SR,end=r/SR,speaker=who,margin=method,cores=cores,switches=switches))
    del s;extraction=time.monotonic()-tick
    t=time.monotonic();words,_=native_read(draft,items,folder);decode=time.monotonic()-t
    out=[]
    for w in words:
        if not key(w) or not overlap(w,turns):continue
        if any(w['speaker']==q['speaker'] and w['margin']==q['margin'] and q['start']<=mid(w)<q['end'] and safe_word(w,q['cores'],q['switches']) for q in items):
            out.append({k:v for k,v in w.items() if k!='margin'})
    return out,[(a,b) for q in items for a,b in q['cores']],dict(stats,extractionSeconds=extraction,readSeconds=decode,selectedWords=len(out),speakerStreams=len(items))
def test():
    pair_test();temporal_test();print('TEMPORALTRIAL203_TESTS_PASS',flush=True)
def trial(case,fmt,audio,ref,cv,scv,modeldir,index):
    from overlap124 import anchors
    duration=len(audio)/SR
    with tempfile.TemporaryDirectory() as d:
        folder=Path(d);row=acoustic(fmt,folder,audio,'shared');primary_select(row,cv,scv)
        primary=row['result'];raw=row['raw'];turns=raw['diarization'];views=row['views'];basecost=row['cost']
        def score(variant,out,seconds,detail):
            print('TEMPORAL203_RESULT',json.dumps(dict(case=case,variant=variant,metrics=overlap_metrics(ref,out,turns),seconds=seconds,speed=duration/seconds,details=detail)),flush=True)
        score('shared-posterior',primary,basecost,row['detail'])
        t=time.monotonic();chosen,ps=plan_grouped(audio,turns,primary,raw,.18,False,pair_only=True,selection='optimal')
        labels,m,enrolled=enrollment(audio,turns,primary,raw);model=get_extractor(modeldir);profiles=anchors(model,audio,labels,m,enrolled);common=time.monotonic()-t
        draft=APP/'models'/('ultra-draft-u8' if fmt=='unsigned' else 'ultra-draft-lab')
        routes=['original','temporal'];routes=routes[::-1] if index%2 else routes
        for name in routes:
            t=time.monotonic();ja,cores,stats=run_route(name,modeldir/'noisy.onnx',model,profiles,labels,m,audio,turns,chosen,folder,draft,raw,name)
            out,detail=verify(primary,ja,turns,cores,views,cv,scv)
            score(name+'-verified',out,basecost+common+(time.monotonic()-t),dict(detail,stats=stats,plan=ps,profileSeconds=common,profiles=len(profiles)))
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
        modeldir=Path(d);provision_noisy(modeldir);first=embedding_model(modeldir);del first
        for i,(case,prep) in enumerate(cases):
            try:
                ref=prep()
                with wave.open(str(DIR/'meeting.wav'),'rb') as f:
                    assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,SR,2);audio=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(np.float32)/32768
                assert case not in cv[case]['trainingCases'] and case not in scv[case]['trainingCases']
                trial(case,fmt,audio,ref,cv[case],scv[case],modeldir,i)
            except Exception as e:failed+=1;print('TEMPORAL203_FAILURE',case,type(e).__name__,str(e)[:220],flush=True);import traceback;traceback.print_exc()
    if failed:raise SystemExit(f'{failed} incomplete benchmark cases')

