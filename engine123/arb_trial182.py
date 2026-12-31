"""One-read acoustic route arbitration for real two-speaker overlap.
Noisy ConvTasNet and recording-adaptive spectral dictionaries compete
before any ASR. Independent CAM++ embeddings and exclusive leakage
select a verified physical waveform; no lexical/reference scoring.
"""
from pathlib import Path
import os,sys,time,json,tempfile,wave,hashlib
for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[v]='2'
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/p) for p in ('engine123','engine122','engine121','engine120','engine119','engine118','engine114','prior/speech')]+[str(APP/'engine'),str(APP)]
import numpy as np
from collections import Counter
from pair_plan176 import plan_grouped
from pair_trial176 import load_model,infer,match_gain
from hybrid_trial181 import provision
from isolator167 import enrollment,mask_section
from isolation170 import get_extractor
from shared166 import acoustic,select
from budget169 import verify
from lattice import key,mid
from local_overlap_fusion import overlap
from overlap_metrics124 import overlap_metrics
import dict179 as adaptive
SR=16000
def power(x):return float(np.mean(np.asarray(x,dtype=np.float64)**2))+1e-12
def signed_margin(a,b):
    # Two independent profiles on the SAME candidate samples.
    return .8*(a-b)+.2*a
def route_quality(model,z,local,labels,pair,profiles,mapping,method):
    from overlap124 import embed
    total=local.sum(axis=0);shared=local[labels.index(pair[0])]&local[labels.index(pair[1])]
    out=[]
    for i,who in enumerate(pair):
        other=pair[1-i];src=z[mapping[i]];a=local[labels.index(who)];b=local[labels.index(other)]
        m=shared if shared.sum()>=.55*SR else a
        e=embed(model,src[m]) if m.sum()>=.55*SR else None
        own=float(e@profiles[who]) if e is not None else None
        opp=float(e@profiles[other]) if e is not None else None
        ownsolo=a&(total==1);oppsolo=b&(total==1)
        # The speaker must be present during genuine co-speech. A
        # model that only retains exclusive voice must not score well.
        sh=power(src[shared]) if shared.any() else 0.
        if sh<1e-9:return None
        score=signed_margin(own,opp) if own is not None else -.10
        if own is None:score-=.05
        if ownsolo.sum()>=.12*SR and oppsolo.sum()>=.12*SR:
            # Normalize the local interference leakage by the mixture
            # estimated source energy. Both route outputs retain clock.
            contrast=10*np.log10(power(src[ownsolo])/power(src[oppsolo]))
            score+=.08*np.tanh(contrast/10.)
        if method=='short':score-=.10
        out.append(dict(score=float(score),overlapEmbedding=bool(e is not None and np.array_equal(m,shared))))
    return out
def correlate(a,b,mask):
    if mask.sum()<.08*SR:return 1.
    a=np.asarray(a[mask],np.float64);b=np.asarray(b[mask],np.float64);a-=a.mean();b-=b.mean()
    return abs(float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)+1e-12)))
def choose(candidates,mode,shared):
    if not candidates:return []
    if mode in ('noisy','dictionary'):
        if mode not in candidates:return []
        return [(mode,0),(mode,1)]
    # Prefer stable two-sided identity and only select a mixed pair if
    # both candidates passed identity and output voices are distinct.
    pair=max(candidates,key=lambda k:(sum(v['score'] for v in candidates[k]['quality']),k=='noisy'))
    if mode=='pair':return [(pair,0),(pair,1)]
    assert mode=='target'
    names=[max(candidates,key=lambda k:(candidates[k]['quality'][i]['score'],k=='noisy')) for i in (0,1)]
    if names[0]!=names[1]:
        y=candidates[names[0]]['audio'][0];z=candidates[names[1]]['audio'][1]
        if correlate(y,z,shared)>.75:names=[pair,pair]
    return [(names[i],i) for i in (0,1)]
def identify(model,z,local,labels,pair,profiles,route):
    from overlap124 import identity
    from short_residual import residual_identity
    mapping,sim=identity(model,z,local,labels,pair,profiles);method='both'
    if mapping is None:
        retry=residual_identity(z,local,labels,pair,sim)
        if retry is None:return None
        mapping,_=retry;method='short'
    if route=='dictionary' and list(mapping)!=[0,1]:return None
    quality=route_quality(model,z,local,labels,pair,profiles,mapping,method)
    if quality is None:return None
    return dict(audio=z[list(mapping)],quality=quality,method=method)
def test():
    adaptive.test()
    t=np.arange(SR)/SR;a=np.sin(2*np.pi*440*t);b=np.sin(2*np.pi*330*t);m=np.ones(SR,bool)
    def cand(x,y,q,r):return dict(audio=np.stack([x,y]),quality=[dict(score=q),dict(score=r)])
    candidates={'noisy':cand(a,b,.9,.2),'dictionary':cand(a,b,.3,.8)}
    assert choose(candidates,'pair',m)==[('noisy',0),('noisy',1)]
    assert choose(candidates,'target',m)==[('noisy',0),('dictionary',1)]
    candidates['dictionary']=cand(b,a,.3,.8)
    assert choose(candidates,'target',m)==[('noisy',0),('noisy',1)]
    assert choose({'noisy':candidates['noisy']},'dictionary',m)==[]
    assert signed_margin(.8,.3)>signed_margin(.7,.6)
    print('ARB182_TESTS_PASS',flush=True)
def trial(case,fmt,audio,ref,cv,scv,modeldir,index):
    from overlap124 import anchors
    from vox_trial import native_read
    duration=len(audio)/SR
    with tempfile.TemporaryDirectory() as d:
        folder=Path(d);row=acoustic(fmt,folder,audio,'shared');select(row,cv,scv)
        primary=row['result'];raw=row['raw'];turns=raw['diarization'];views=row['views'];basecost=row['cost']
        def score(variant,out,seconds,detail):
            print('ARB182_RESULT',json.dumps(dict(case=case,variant=variant,metrics=overlap_metrics(ref,out,turns),seconds=seconds,speed=duration/seconds,details=detail)),flush=True)
        score('shared-posterior',primary,basecost,row['detail'])
        t=time.monotonic()
        chosen,plan=plan_grouped(audio,turns,primary,raw,.24,False,selection='optimal',pair_only=True)
        labels,m,enrolled=enrollment(audio,turns,primary,raw);model=get_extractor(modeldir)
        profiles=anchors(model,audio,labels,m,enrolled);common=time.monotonic()-t
        t=time.monotonic();net=load_model(modeldir/'noisy.onnx');costs={'noisy':time.monotonic()-t}
        t=time.monotonic();dictionary,noise,training=adaptive.enroll(audio,turns,raw,labels);costs['dictionary']=time.monotonic()-t
        stat=Counter();windows=[]
        # Shared extraction benchmark, measured route-specific time
        # charged separately even when subsequent read is cache-identical.
        for j,q in enumerate(chosen):
            l,r=q['l'],q['r'];pair=q['labels'];x=audio[l:r]
            if not all(s in profiles for s in pair):stat['noProfiles']+=1;continue
            local=mask_section(m,l,r);candidates={}
            for route in ('noisy','dictionary'):
                tick=time.monotonic()
                z=match_gain(x,infer(net,x)) if route=='noisy' else adaptive.separate(x,l,pair,raw,dictionary,noise,'activity')
                stat[route+'Attempted']+=1
                if z is not None:
                    c=identify(model,z,local,labels,pair,profiles,route)
                    if c is not None:
                        candidates[route]=c;stat[route+'Accepted']+=1
                        stat[route+'OverlapEmbeddings']+=sum(v['overlapEmbedding'] for v in c['quality'])
                costs[route]+=time.monotonic()-tick
            if candidates:
                shared=local[labels.index(pair[0])]&local[labels.index(pair[1])]
                windows.append((j,q,candidates,shared))
        del net
        draft=APP/'models'/('ultra-draft-u8' if fmt=='unsigned' else 'ultra-draft-lab')
        modes=['noisy','dictionary','pair','target'];modes=modes[index%4:]+modes[:index%4]
        files={};write_cost={};cache={}
        for mode in modes:
            t=time.monotonic();items=[];sign=[];counts=Counter();cached_write_charge=0.
            for j,q,candidates,shared in windows:
                l,r=q['l'],q['r'];pair=q['labels']
                chosen_sources=choose(candidates,mode,shared)
                if len(chosen_sources)==2 and chosen_sources[0][0]!=chosen_sources[1][0]:counts['mixedPairs']+=1
                for route,i in chosen_sources:
                    who=pair[i];cores=[(a/SR,b/SR) for a,b,s in q['cores'] if s==who]
                    if not cores:continue
                    uid=(j,route,i);src=candidates[route]['audio'][i];peak=float(np.max(np.abs(src)))
                    if peak<1.e-5:continue
                    if uid not in files:
                        start=time.monotonic();f=folder/('source-'+str(len(files))+'.pcm');(src*min(8.,.5/peak)).astype('<f4').tofile(f);files[uid]=f;write_cost[uid]=time.monotonic()-start
                    else:cached_write_charge+=write_cost[uid]
                    sign.append(uid);counts[route+'Streams']+=1
                    items.append(dict(path=str(files[uid]),start=l/SR,end=r/SR,speaker=who,margin=candidates[route]['method'],cores=cores))
            prep=time.monotonic()-t+cached_write_charge
            sign=tuple(sign);reused=sign in cache
            if reused:words,readtime=cache[sign]
            else:
                tick=time.monotonic();words,_=native_read(draft,items,folder);readtime=time.monotonic()-tick;cache[sign]=(words,readtime)
            t=time.monotonic();ja=[]
            for w in words:
                if not key(w) or not overlap(w,turns):continue
                if any(w['speaker']==q['speaker'] and any(a<=mid(w)<b for a,b in q['cores']) for q in items):ja.append({k:v for k,v in w.items() if k!='margin'})
            cores=[(a,b) for q in items for a,b in q['cores']]
            out,detail=verify(primary,ja,turns,cores,views,cv,scv)
            extraction=costs[mode] if mode in costs else sum(costs.values())
            score(mode+'-verified',out,basecost+common+extraction+prep+readtime+time.monotonic()-t,dict(detail,plan=plan,counts=dict(counts),extractionStats=dict(stat),dictionaryTrainingFrames=training,extractionSeconds=extraction,readerSeconds=readtime,reusedIdenticalRead=reused,candidateWords=len(ja),streams=len(items)))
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
        modeldir=Path(d);provision(modeldir);e=embedding_model(modeldir);del e
        for i,(case,prep) in enumerate(cases):
            try:
                ref=prep()
                with wave.open(str(DIR/'meeting.wav'),'rb') as f:
                    assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,SR,2);audio=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(np.float32)/32768
                assert case not in cv[case]['trainingCases'] and case not in scv[case]['trainingCases']
                trial(case,fmt,audio,ref,cv[case],scv[case],modeldir,i)
            except Exception as e:failed+=1;print('ARB182_FAILURE',case,type(e).__name__,str(e)[:220],flush=True);import traceback;traceback.print_exc()
    if failed:raise SystemExit(f'{failed} incomplete benchmark cases')
