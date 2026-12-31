"""Research-only independent voice-isolation diagnosis and residual draft.
The previous model-internal identity gate nearly rejected all windows.
Evaluate real isolated waveform on same residual candidate windows with
a separate CAM++ verification network and a diagnostic ungated view.
No reference is used to plan, isolate, verify or generate a hypothesis.
"""
from pathlib import Path
import sys,os,time,json,tempfile,wave
from collections import Counter
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/p) for p in ('engine123','engine122','engine121','engine120','engine119','engine118','engine114','prior/speech')]+[str(APP/'engine'),str(APP)]
import numpy as np
from isolator167 import enrollment,delayed,mask_section,runtime,MODEL,unit
from shared166 import acoustic,select as primary_select
import packed_target_plan as packing
from lattice import mid,key,word_support
from local_overlap_fusion import local_merge,overlap
from overlap_metrics124 import overlap_metrics
SR=packing.SR
def ratio(x,y,m):return (float(np.mean(y[m]**2))+1e-9)/(float(np.mean(x[m]**2))+1e-9)
def verify(target,other,rawtarget,rawother,ownratio=None,oppratio=None):
    if target is None or other is None:return False
    if target<.20:return False
    good=target-other>=.045
    improvement=(rawtarget is not None and rawother is not None and target-other>=.015 and (target-other)-(rawtarget-rawother)>=.08)
    attenuation=(ownratio is not None and oppratio is not None and ownratio>=.10 and ownratio>=1.5*oppratio and target-other>=-.015)
    return bool(good or improvement or attenuation)
def test():
    assert verify(.7,.4,.55,.5)
    assert not verify(.4,.6,.4,.6)
    assert verify(.5,.47,.3,.5)
    assert not verify(None,.4,.5,.4)
    assert verify(.5,.51,.5,.51,.8,.1)
    assert not verify(.5,.51,.5,.51,.1,.8)
    print('ISOLATION170_TESTS_PASS',flush=True)
def get_extractor(folder):
    import sherpa_onnx
    from overlap124 import EMBED
    cfg=sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(folder/EMBED),num_threads=2,debug=False,provider='cpu')
    assert cfg.validate();return sherpa_onnx.SpeakerEmbeddingExtractor(cfg)
def extract(audio,turns,primary,raw,plan,mod,model,folder):
    from overlap124 import anchors,embed
    labels,m,enrolled=enrollment(audio,turns,primary,raw);stats=Counter(enrolledSpeakers=len(enrolled))
    if len(enrolled)<2:return [],dict(stats)
    # Independent voice embeddings from multiple real exclusive excerpts.
    profiles=anchors(model,audio,labels,m,enrolled);stats['independentProfiles']=len(profiles)
    mod.load_model.cache_clear()
    def stream():return mod.OnnxStream(MODEL/'int8',num_threads=1,live_enroll=False,gate=None,max_frames=16)
    items=[]
    for pack in plan['packs']:
        who=pack['speaker']
        if who not in enrolled:stats['noEnrollment']+=len(pack['pieces']);continue
        for piece in pack['pieces']:
            l,r=piece['window'];i=labels.index(who);lm=mask_section(m,l,r);co=lm[i]&(lm.sum(axis=0)>=2)
            own=lm[i]&(lm.sum(axis=0)==1);opp=(~lm[i])&(lm.sum(axis=0)==1)
            keep=np.zeros(r-l,bool)
            for a,b in piece['cores']:keep[a-l:b-l]=True
            keep&=co
            if keep.sum()<.10*SR:stats['tooShort']+=1;continue
            x=audio[l:r];s=stream()
            try:s.set_enrollment(enrolled[who]);y=delayed(s,x)
            finally:s.close()
            stats['attempted']+=1;stats['isolationSamples']+=len(x)
            if np.allclose(x,y,atol=1e-7,rtol=1e-5) or float(np.mean(y[keep]**2))<1e-8:stats['silentOrBypass']+=1;continue
            # All candidate windows are measured offline. Unverified output
            # is strictly diagnostic, not authorization to relabel speech.
            competitors=[j for k,j in enumerate(labels) if k!=i and (lm[k]&keep).sum()>=.06*SR]
            comp=[j for j in competitors if j in profiles]
            measure=lm[i]&(keep|own)
            tar=other=rt=ro=None
            if who in profiles and comp and len(comp)==len(competitors) and measure.sum()>=.55*SR:
                zy=embed(model,y[measure]);zx=embed(model,x[measure])
                if zy is not None:
                    tar=float(zy@profiles[who]);other=max(float(zy@profiles[j]) for j in comp)
                    stats['independentMeasured']+=1
                    if zx is not None:rt=float(zx@profiles[who]);ro=max(float(zx@profiles[j]) for j in comp)
            a=ratio(x,y,own) if own.sum()>=.12*SR else None
            b=ratio(x,y,opp) if opp.sum()>=.12*SR else None
            confirmed=verify(tar,other,rt,ro,a,b)
            if confirmed:stats['verified']+=1
            else:stats['unverified']+=1
            # Unconditioned draft hears actual isolated voice across this
            # exact input window. Level-match only from real nearby solo
            # speech; preserve sample count and compensate model delay.
            if a is not None:y=y*float(np.clip(np.sqrt(1/max(a,1e-8)),.65,1.8))
            y=np.clip(y,-1.,1.).astype('<f4');assert len(y)==r-l
            dest=folder/('isolated-'+str(len(items))+'.pcm');y.tofile(dest)
            items.append(dict(path=str(dest),start=l/SR,end=r/SR,speaker=who,margin=0.,cores=[(x/SR,y/SR) for x,y in piece['cores']],verified=confirmed))
    return items,dict(stats)
def filtered(words,items,turns):
    out=[]
    for w in words:
        if not key(w) or not overlap(w,turns):continue
        if any(w['speaker']==i['speaker'] and any(a<=mid(w)<b for a,b in i['cores']) for i in items):
            out.append({k:v for k,v in w.items() if k!='margin'})
    return out
def trial(name,fmt,audio,ref,cv,scv,mod,modeldir):
    from vox_trial import native_read
    duration=len(audio)/SR
    with tempfile.TemporaryDirectory() as d:
        folder=Path(d);row=acoustic(fmt,folder,audio,'shared');primary_select(row,cv,scv)
        raw=row['raw'];turns=raw['diarization'];primary=row['result'];views=row['views'];basecost=row['cost']
        def score(variant,out,seconds,detail):
            print('ISOLATION170_RESULT',json.dumps(dict(case=name,variant=variant,metrics=overlap_metrics(ref,out,turns),seconds=seconds,speed=duration/seconds,details=detail)),flush=True)
        score('shared-posterior',primary,basecost,row['detail'])
        tick=time.monotonic();plan,ps=packing.plan(audio,turns,primary,.28);model=get_extractor(modeldir)
        items,stats=extract(audio,turns,primary,raw,plan,mod,model,folder)
        extracttime=time.monotonic()-tick
        draft=APP/'models'/('ultra-draft-u8' if fmt=='unsigned' else 'ultra-draft-lab')
        # Actual one-load batch of isolated real acoustic windows. Both
        # policies charge full diagnostic read cost (conservative).
        tick=time.monotonic();words,rt=native_read(draft,items,folder);decode=time.monotonic()-tick
        for mode in ('ungated-diagnostic','independent-verified'):
            tick=time.monotonic();chosen=items if mode=='ungated-diagnostic' else [i for i in items if i['verified']]
            wd=filtered(words,chosen,turns);cores=[(a,b) for i in chosen for a,b in i['cores']]
            if wd:
                merged,_,_=local_merge(primary,wd,turns,cores,False)
                # Preserve existing selection except locally observed
                # new acoustic words; only consider new view for sequence.
                import sequence147 as seq,speaker139 as sp
                from shared166 import mdl
                v={'isolated':dict(family='packed',seconds=decode,words=wd,turns=turns,cores=cores)}
                a=seq.candidate_actions(merged,turns,v);out,s=seq.apply(merged,turns,a,seq.probabilities(mdl(scv),a),.30,.70)
                eligible={i for i,w in enumerate(out) if any(a<=mid(w)<b for a,b in cores) and any(key(w)==key(q) and abs(mid(w)-mid(q))<=.4 for q in wd)}
                out,ss=sp.apply(out,[a for a in sp.candidates(out,turns,dict(views,**v)) if a['index'] in eligible],mdl(cv),.57,.46,.10)
            else:out=primary;s={};ss={}
            score(mode,out,basecost+extracttime+decode+time.monotonic()-tick,dict(stats,extractionSeconds=extracttime,decodeSeconds=decode,actualCandidateWords=len(wd),selectedWindows=len(chosen),sequence=s,speaker=ss,plan=ps))
if __name__=='__main__':
    test()
    if '--test' in sys.argv:raise SystemExit(0)
    from fixtures import DIR
    from meeting_fixed import prepare as fixture
    from overlap124 import embedding_model
    import maptask
    cv=json.loads((ROOT/'engine123/speaker143-cv.json').read_text());scv=json.loads((ROOT/'engine123/sequence147-cv.json').read_text());fmt=os.environ['TM_INT_FORMAT'];mod=runtime();failed=0
    cases=[('AMI-'+n,lambda n=n,s=s:fixture(n,DIR,s,120)) for n,s in (('ES2004a',780),('ES2011a',730),('ES2009a',1130))]+[('MapTask-'+c[0],lambda c=c:maptask.prepare(c,DIR,APP/'models'/'fixture-lab')) for c in maptask.DEV]
    with tempfile.TemporaryDirectory() as models:
        modeldir=Path(models);first=embedding_model(modeldir);del first
        for name,prep in cases:
            try:
                ref=prep()
                with wave.open(str(DIR/'meeting.wav'),'rb') as f:
                    assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,SR,2);audio=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(np.float32)/32768
                assert name not in cv[name]['trainingCases'] and name not in scv[name]['trainingCases']
                trial(name,fmt,audio,ref,cv[name],scv[name],mod,modeldir)
            except Exception as e:failed+=1;print('ISOLATION170_FAILURE',name,type(e).__name__,str(e)[:220],flush=True);import traceback;traceback.print_exc()
    if failed:raise SystemExit(f'{failed} incomplete benchmark cases')

