"""Target-conditioned recognition with speaker-aware spectral preprocessing.
One packed decode per target; no reference-informed source selection or text
generation. Mix original context with a verified target view only inside native
co-speech. No user audio or transcript leaves the local inference process.
"""
from pathlib import Path
import os,sys,time,json,tempfile,wave,subprocess,copy
from collections import Counter
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/p) for p in ('engine123','engine122','engine121','engine120','engine119','engine118','engine114','prior/speech')]+[str(APP/'engine'),str(APP)]
import numpy as np
from scipy.ndimage import uniform_filter1d
import adaptive_overlap as adaptive
import overlap124 as core
import packed_target_plan as packing
from rawpair124 import fused
from vox_trial import SR,FRAME,native_pipeline,enrollment,intervals
from short_residual import residual_identity
from overlap_metrics124 import overlap_metrics
from local_overlap_fusion import local_merge
from evidence124 import make,emit

def blend(x,target,mask,alpha=.80):
    if x.shape!=target.shape or x.shape!=mask.shape or not np.isfinite(target).all():raise ValueError('target waveform mismatch')
    # Fade the transition. Never alter adjacent speech or the source clock.
    fade=uniform_filter1d(mask.astype(np.float32),size=int(.06*SR),mode='constant')
    weight=alpha*np.clip(fade,0.,1.)
    return ((1-weight)*x+weight*target).astype(np.float32)

def enhance(audio,turns,base,model,plan):
    t=time.monotonic();labels,m,seed=enrollment(audio,turns,base);anchors=core.anchors(model,audio,labels,m,seed)
    trained,noise=adaptive.train(audio,turns);prep=time.monotonic()-t
    result=copy.deepcopy(plan);chunks=[];offset=0;stats=Counter()
    for p in result['packs']:
        who=p['speaker']
        if who not in trained or who not in anchors:stats['unenrolledPack']+=1;continue
        i=labels.index(who)
        for piece in p['pieces']:
            l,h=piece['window'];chunk=audio[l:h].copy();changed=False
            # Process exact two-speaker cores only. Distinct overlaps can
            # have different competing speakers, even in the same pack.
            ml=l//FRAME;mh=min(m.shape[1],(h+FRAME-1)//FRAME)
            count=m[:,ml:mh].sum(axis=0)
            cores=np.zeros(mh-ml,bool)
            for a,b in piece['cores']:cores[max(0,a//FRAME-ml):min(mh-ml,(b+FRAME-1)//FRAME-ml)]=True
            for j,other in enumerate(labels):
                if j==i or other not in trained or other not in anchors:continue
                pair=(who,other);active=m[i,ml:mh]&m[j,ml:mh]&(count==2)&cores
                for a,b in intervals(active):
                    if b-a<4:continue
                    ca=max(l,(ml+a)*FRAME);cb=min(h,(ml+b)*FRAME)
                    if cb-ca<.075*SR:continue
                    # Normal original context is retained around short
                    # interruptions. Independent source identity confirms
                    # the spectral target before modifying the mixture.
                    left=max(0,ca-int(.70*SR));right=min(len(audio),cb+int(.70*SR))
                    local=core.sample_mask(m,left,right);foreign=[q for q in range(len(labels)) if q not in (i,j)]
                    if foreign and np.mean(np.any(local[foreign],axis=0))>.15:stats['thirdVoice']+=1;continue
                    stats['attempted']+=1
                    x=audio[left:right];y=adaptive.separate(x,pair,turns,left/SR,trained,noise)
                    if y is None or not np.isfinite(y).all():stats['failedSource']+=1;continue
                    mapping,sim=core.identity(model,y,local,labels,pair,anchors)
                    if mapping is None:
                        rescue=residual_identity(y,local,labels,pair,sim)
                        if rescue is not None:mapping=rescue[0]
                    if mapping is None or tuple(mapping)!=(0,1):stats['ambiguous']+=1;continue
                    co=(local[i]&local[j])&(local.sum(axis=0)==2)
                    if co.sum()<.075*SR:stats['noAcousticOverlap']+=1;continue
                    target=y[0].copy()
                    # Restore the original target's approximate amplitude
                    # using only verified exclusive local speech; never
                    # peak-normalize tiny noise into a new word.
                    solo=local[i]&(local.sum(axis=0)==1)
                    if solo.sum()>=.12*SR:
                        fac=np.sqrt((np.mean(x[solo]**2)+1e-9)/(np.mean(target[solo]**2)+1e-9))
                        target*=float(np.clip(fac,.7,1.9))
                    if np.mean(target[co]**2)<1e-8:stats['silentSource']+=1;continue
                    keep=np.zeros(len(x),bool);keep[ca-left:cb-left]=co[ca-left:cb-left]
                    mixed=blend(x,target,keep)
                    aa=max(l,left);bb=min(h,right)
                    # Only replace the selected core and crossfade border.
                    aa=max(aa,ca-int(.035*SR));bb=min(bb,cb+int(.035*SR))
                    chunk[aa-l:bb-l]=mixed[aa-left:bb-left]
                    changed=True;stats['enhancedCores']+=1;stats['enhancedSamples']+=int(cb-ca)
            if changed:
                piece['enhancedOffset']=offset;chunks.append(chunk);offset+=len(chunk);stats['enhancedPieces']+=1
    out=np.concatenate(chunks).astype('<f4') if chunks else np.zeros(0,dtype='<f4')
    return result,out,dict(stats,prepSeconds=prep,totalSeconds=time.monotonic()-t,sidecarSeconds=len(out)/SR,enhancedCoreSeconds=stats['enhancedSamples']/SR)

def decode(fmt,audio,plan,temp,enhanced=None):
    if not plan['packs']:return dict(words=[],seconds=0.,decodedSeconds=0.,discarded=0)
    model=APP/'models/ultra121'/('ultra-u8' if fmt=='unsigned' else 'ultra-int8')
    pcm=temp/'precondition.pcm';data=temp/'precondition.json';out=temp/'precondition-out.json'
    tick=time.monotonic();audio.astype('<f4').tofile(pcm);data.write_text(json.dumps(plan))
    sidecar=data.with_suffix('.f32')
    if enhanced is not None:enhanced.tofile(sidecar)
    elif sidecar.exists():sidecar.unlink()
    exe=ROOT/'engine123/hybrid/target/release/packed_targets134.exe'
    r=subprocess.run([exe,model,pcm,data,out,'soft-primed'],stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,timeout=900)
    if r.returncode:raise RuntimeError(r.stderr.decode('utf8','replace')[-500:])
    result=json.loads(out.read_text());result['seconds']=time.monotonic()-tick
    assert result['decodedSeconds']<=sum(v['reservedSamples'] for v in plan['packs'])/SR+.001
    return result

def trial(name,fmt,audio,ref,model,prepared=None):
    with tempfile.TemporaryDirectory() as d:
        temp=Path(d)
        if prepared is None:
            t=time.monotonic();raw,_,_=native_pipeline(fmt,audio,temp,.20)
            turns=raw['diarization'];base=fused(raw['draft'],raw['conditioned'],turns);base_t=time.monotonic()-t
        else:
            raw,base,base_t=prepared;turns=raw['diarization']
        t=time.monotonic();plan,ps=packing.plan(audio,turns,base,.40);plan_t=time.monotonic()-t
        cores=[(a/SR,b/SR) for p in plan['packs'] for piece in p['pieces'] for a,b in piece['cores']]
        baseline=decode(fmt,audio,plan,temp);native_extra=plan_t+baseline['seconds']
        ep,sig,es=enhance(audio,turns,base,model,plan)
        # Both decoders use exactly the same native target core/primer plan.
        # If identity gating rejects all proposed adjustments, reuse the
        # equivalent raw decode rather than spending a second model pass.
        enhanced=decode(fmt,audio,ep,temp,sig) if len(sig) else baseline
        enhanced_extra=plan_t+es['totalSeconds']+enhanced['seconds']
        variants=[('baseline',base,base_t,{})];length=len(audio)/SR;views={'native':dict(family='native',seconds=0.,words=raw['conditioned'],turns=turns,cores=[(0.,length)])}
        for label,read,cost in [('packed-native',baseline,native_extra),('packed-enhanced',enhanced,enhanced_extra)]:
            t=time.monotonic();out,_,stats=local_merge(base,read['words'],turns,cores,False)
            dt=time.monotonic()-t;variants.append((label,out,base_t+cost+dt,dict(fusion=stats,decodedSeconds=read['decodedSeconds'],decodedWords=len(read['words']))))
            views[label]=dict(family='packed',seconds=cost,words=read['words'],turns=turns,cores=cores)
        # Reference text and reference channels are used ONLY here, once all
        # output variants have been generated and frozen.
        for label,out,secs,details in variants:
            print('PRECONDITION134_RESULT',json.dumps(dict(case=name,variant=label,metrics=overlap_metrics(ref,out,turns),seconds=secs,speed=length/secs,**details,plan=ps,enhancement=es if label=='packed-enhanced' else {})),flush=True)
        emit(make(name,ref,base,turns,views,base_t,length))

def test():
    x=np.ones(SR,dtype=np.float32)*.2;y=x/2;mask=np.zeros(SR,bool);mask[4000:8000]=True
    a=blend(x,y,mask);assert np.array_equal(a[:3000],x[:3000]) and np.array_equal(a[9000:],x[9000:])
    assert abs(a[6000]-.12)<1e-6 and len(a)==len(x)
    print('PRECONDITION134_TESTS_PASS',flush=True)
if __name__=='__main__':
    test()
    if '--test' in sys.argv:raise SystemExit(0)
    from fixtures import DIR
    from meeting_fixed import prepare
    import maptask
    family=os.environ['QA_CASE'];fmt=os.environ['TM_INT_FORMAT']
    cases=[('AMI-'+n,lambda n=n,s=s:prepare(n,DIR,s,120)) for n,s in (('ES2004a',780),('ES2011a',730),('ES2009a',1130))] if family=='ami' else [('MapTask-'+c[0],lambda c=c:maptask.prepare(c,DIR,APP/'models'/'fixture-lab')) for c in maptask.DEV]
    with tempfile.TemporaryDirectory() as d:
        model=core.embedding_model(Path(d));failed=0
        for name,prepare_case in cases:
            try:
                ref=prepare_case()
                with wave.open(str(DIR/'meeting.wav'),'rb') as f:
                    assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,SR,2)
                    audio=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(np.float32)/32768
                trial(name,fmt,audio,ref,model)
            except Exception as e:
                failed+=1;print('PRECONDITION134_CASE_FAILURE',name,type(e).__name__,str(e)[:500],flush=True)
                import traceback;traceback.print_exc()
        if failed:raise SystemExit(f'{failed} incomplete benchmark cases')
