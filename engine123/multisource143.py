"""Multi-voice target conditioning for overlap recovery.
Generalize recording-local spectral dictionaries to up to four actual
native-diarized speakers, preserve the mixture clock, and independently
verify target identity before modifying a single target-conditioned read.
"""
from pathlib import Path
import os,sys,time,json,tempfile,copy,wave
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
os.environ.setdefault('OMP_NUM_THREADS','2')
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/p) for p in ('engine123','engine122','engine121','engine120','engine119','engine118','engine114','prior/speech')]+[str(APP/'engine'),str(APP)]
from collections import Counter
import numpy as np
from scipy.signal import istft
import adaptive_overlap as adaptive
import overlap124 as core
from vox_trial import SR,FRAME,enrollment,intervals,native_pipeline
from short_residual import residual_identity
from precondition134 import blend,decode
from rawpair124 import fused
from local_overlap_fusion import local_merge
from overlap_metrics124 import overlap_metrics
from evidence124 import make,emit
import packed_target_plan as packing
import dilation136 as dil
from voice_context140 import trial as voice_trial

def separate(x,voices,turns,start,trained,noise,iterations=18):
    if not 2<=len(voices)<=4 or len(x)<adaptive.FFT or any(k not in trained for k in voices):return None
    t,z=adaptive.spec(x);v=np.maximum(np.abs(z).astype(np.float32),adaptive.EPS)
    total=np.maximum(v.sum(axis=0,keepdims=True),adaptive.EPS);v/=total
    bases=[trained[w] for w in voices]
    if noise is not None:bases.append(noise)
    dims=[b.shape[1] for b in bases];d=np.concatenate(bases,axis=1).astype(np.float32)
    activity=adaptive.activity_at(turns,t+start,list(voices),.075)
    penalty=np.ones((d.shape[1],v.shape[1]),np.float32);pos=0
    for i,g in enumerate(dims):
        if i<len(voices):penalty[pos:pos+g,~activity[i]]=2.0
        else:penalty[pos:pos+g]=1.15
        pos+=g
    h=np.maximum(d.T@v,adaptive.EPS)
    h/=np.maximum(h.sum(axis=0,keepdims=True),adaptive.EPS)
    for _ in range(iterations):
        est=np.maximum(d@h,adaptive.EPS)
        h*=((d.T@(v/est))/penalty);h=np.maximum(h,adaptive.EPS)
    offset=0;amps=[]
    for g in dims:
        amps.append(d[:,offset:offset+g]@h[offset:offset+g]);offset+=g
    p=np.stack(amps)**1.7;den=np.maximum(p.sum(axis=0),adaptive.EPS);sources=[]
    for i in range(len(voices)):
        _,y=istft(z*np.clip(p[i]/den,0.,1.),fs=SR,nperseg=adaptive.FFT,noverlap=adaptive.FFT-adaptive.HOP,nfft=adaptive.FFT,input_onesided=True,boundary=True)
        y=np.asarray(y[:len(x)],np.float32)
        if len(y)<len(x):y=np.pad(y,(0,len(x)-len(y)))
        if not np.isfinite(y).all():return None
        sources.append(y)
    return np.stack(sources)

def verify(model,sources,local,labels,voices,anchors):
    if len(voices)==2:
        mp,sim=core.identity(model,sources,local,labels,voices,anchors)
        if mp is None:
            rescue=residual_identity(sources,local,labels,voices,sim)
            if rescue is not None:mp=rescue[0]
        return mp is not None and tuple(mp)==(0,1)
    # Multivoice source order is the dictionary's target order. Require
    # target AND a second output to match independent actual voiceprints;
    # no permutation is imposed if the acoustics contradict dictionary.
    verified=[];target=voices[0]
    for j,who in enumerate(voices):
        k=labels.index(who);v=core.embed(model,sources[j][local[k]])
        if v is None:continue
        own=float(v@anchors[who]);other=max((float(v@a) for k,a in anchors.items() if k!=who),default=-1.)
        if own>=.30 and own-other>=.10:verified.append(who)
        elif who==target:return False
    return target in verified and len(verified)>=2

def enhance(audio,turns,base,model,plan):
    t=time.monotonic();labels,m,seed=enrollment(audio,turns,base);anchors=core.anchors(model,audio,labels,m,seed)
    trained,noise=adaptive.train(audio,turns);prep=time.monotonic()-t
    p=copy.deepcopy(plan);chunks=[];offset=0;stats=Counter()
    for q in p['packs']:
        who=q['speaker']
        if who not in trained or who not in anchors:stats['missingTargetAnchor']+=1;continue
        i=labels.index(who)
        for piece in q['pieces']:
            l,h=piece['window'];chunk=audio[l:h].copy();changed=False
            ml=l//FRAME;mh=min(m.shape[1],(h+FRAME-1)//FRAME)
            count=m[:,ml:mh].sum(axis=0);cores=np.zeros(mh-ml,bool)
            for a,b in piece['cores']:cores[max(0,a//FRAME-ml):min(mh-ml,(b+FRAME-1)//FRAME-ml)]=True
            runs=intervals(m[i,ml:mh]&(count>=2)&cores)
            for a,b in runs:
                if b-a<4:continue
                ca=max(l,(ml+int(a))*FRAME);cb=min(h,(ml+int(b))*FRAME)
                if cb-ca<.075*SR:continue
                left=max(0,ca-int(.70*SR));right=min(len(audio),cb+int(.70*SR))
                local=core.sample_mask(m,left,right)
                # Include ALL meaningful third/fourth voices in the
                # context rather than rejecting a true changing speaker.
                others=[j for j in range(len(labels)) if j!=i and local[j].sum()>=.075*SR]
                if not others:continue
                if any(labels[j] not in trained or labels[j] not in anchors for j in others):
                    stats['untrainedCompetitor']+=1;continue
                voices=(who,)+tuple(labels[j] for j in others)
                if len(voices)>4:stats['tooManyVoices']+=1;continue
                stats['attempted']+=1;stats['multivoiceAttempts']+=int(len(voices)>2)
                x=audio[left:right];y=separate(x,voices,turns,left/SR,trained,noise)
                if y is None or not verify(model,y,local,labels,voices,anchors):stats['ambiguous']+=1;continue
                co=local[i]&(local.sum(axis=0)>=2);target=y[0].copy()
                solo=local[i]&(local.sum(axis=0)==1)
                if solo.sum()>=.12*SR:
                    gain=np.sqrt((np.mean(x[solo]**2)+1e-9)/(np.mean(target[solo]**2)+1e-9));target*=float(np.clip(gain,.7,1.9))
                if co.sum()<.075*SR or np.mean(target[co]**2)<1e-8:stats['silent']+=1;continue
                keep=np.zeros(len(x),bool);keep[ca-left:cb-left]=co[ca-left:cb-left]
                mixed=blend(x,target,keep)
                aa=max(l,left,ca-int(.035*SR));bb=min(h,right,cb+int(.035*SR))
                chunk[aa-l:bb-l]=mixed[aa-left:bb-left]
                changed=True;stats['enhancedCores']+=1;stats['enhancedSamples']+=int(cb-ca);stats['multivoiceAccepted']+=int(len(voices)>2)
            if changed:
                piece['enhancedOffset']=offset;chunks.append(chunk);offset+=len(chunk);stats['enhancedPieces']+=1
    sig=np.concatenate(chunks).astype('<f4') if chunks else np.zeros(0,dtype='<f4')
    return p,sig,dict(stats,prepSeconds=prep,totalSeconds=time.monotonic()-t,enhancedCoreSeconds=stats['enhancedSamples']/SR,sidecarSeconds=len(sig)/SR)

def virtual(audio,plan,sig=None,rate=.80,cap=.44):
    # Reuse existing proven exact virtual pack plan. Construct each
    # transformed piece from its independently checked enhanced sidecar
    # if present; no path or audio content other than the original piece.
    n=len(audio);chunks=[];offset=0;maps=[];turns=[];packs=[];reserved=0
    G=packing.GUARD;P=packing.PRIME
    def append(x):
        nonlocal offset
        l=offset;chunks.append(x);offset+=len(x);return l,offset
    def cost(q):
        l,r=q['window'];return packing.pad(round((r-l)/rate))
    proposals=[]
    for p in plan['packs']:
        cur=[];used=P+G
        for q in p['pieces']:
            c=cost(q)
            if c+P+G>packing.MAX_PACK:continue
            if cur and used+c+G>packing.MAX_PACK:proposals.append((p,cur,used));cur=[];used=P+G
            used+=c+(G if cur else 0);cur.append(q)
        if cur:proposals.append((p,cur,used))
    proposals.sort(key=lambda q:-sum(b-a for p in q[1] for a,b in p['cores'])/q[2])
    for p,items,charge in proposals:
        if reserved+charge>n*cap:continue
        who=p['speaker'];new=dict(speaker=who,pieces=[],reservedSamples=charge)
        primer=p.get('primer')
        if primer:
            l,r=primer;vl,vr=append(audio[l:r].copy());new['primer']=[vl,vr];turns.append([vl,vr,who])
        else:new['primer']=None
        for q in items:
            l,r=q['window'];source=audio[l:r]
            if sig is not None and 'enhancedOffset' in q:
                a=q['enhancedOffset'];source=sig[a:a+r-l];assert len(source)==r-l
            y=dil.stretch(source,rate);vl,vr=append(y);ratio=len(y)/(r-l)
            def forward(i):return min(vr,max(vl,int(round(vl+(i-l)*ratio))))
            nc=[[forward(a),forward(b)] for a,b in q['cores'] if forward(b)>forward(a)]
            if not nc:raise ValueError('stretch erased core')
            new['pieces'].append(dict(window=[vl,vr],cores=nc));maps.append(dict(source=[l,r],virtual=[vl,vr],speaker=who,cores=q['cores']))
            for a,b,s in plan['turns']:
                a=max(a,l);b=min(b,r)
                if b>a and forward(b)>forward(a):turns.append([forward(a),forward(b),s])
        packs.append(new);reserved+=charge
    wav=np.concatenate(chunks).astype(np.float32) if chunks else np.zeros(0,np.float32)
    v=dict(turns=turns,packs=packs)
    assert len(wav)<=180*SR and reserved<=n*cap+1;packing.validate(v,len(wav),int(n*cap))
    return wav,v,maps,dict(packs=len(packs),pieces=len(maps),reservedSeconds=reserved/SR)

def test():
    n=5*SR;t=np.arange(n)/SR
    voices=(0,1,2);signals=[.1*np.sin(2*np.pi*f*t).astype(np.float32) for f in (190,337,461)]
    turns=[dict(start=0.,end=1.,speaker=0),dict(start=1.,end=2.,speaker=1),dict(start=2.,end=3.,speaker=2)]+[dict(start=3.,end=5.,speaker=i) for i in voices]
    x=np.zeros(n,np.float32)
    for w in turns:x[int(w['start']*SR):int(w['end']*SR)]+=signals[w['speaker']][int(w['start']*SR):int(w['end']*SR)]
    trained,noise=adaptive.train(x,turns);y=separate(x[3*SR:],voices,turns,3.,trained,noise)
    assert y is not None and y.shape==(3,2*SR)
    for i,label in enumerate(voices):
        corr=[abs(np.dot(y[i],q[3*SR:])/(np.linalg.norm(y[i])*np.linalg.norm(q[3*SR:])+1e-9)) for q in signals]
        assert np.argmax(corr)==i,corr
    print('MULTISOURCE143_TESTS_PASS',flush=True)

def trial(name,fmt,audio,ref,model,cv=None):
    with tempfile.TemporaryDirectory() as d:
        temp=Path(d);t=time.monotonic();raw,_,_=native_pipeline(fmt,audio,temp,.20)
        turns=raw['diarization'];base=fused(raw['draft'],raw['conditioned'],turns);bt=time.monotonic()-t
        t=time.monotonic();p,ps=packing.plan(audio,turns,base,.30);pt=time.monotonic()-t
        ep,sig,es=enhance(audio,turns,base,model,p)
        t=time.monotonic();wav,v,maps,vs=virtual(audio,p);vt=time.monotonic()-t
        t=time.monotonic();multi,mv,mm,ms=virtual(audio,ep,sig);mt=time.monotonic()-t
        assert maps==mm and v==mv,'paired source/clock plan changed'
        cores=[(a/SR,b/SR) for q in maps for a,b in q['cores']]
        rd=decode(fmt,wav,v,temp)
        mr=decode(fmt,multi,mv,temp) if len(sig) else rd
        t=time.monotonic();words,rej=dil.restore(rd['words'],maps);rt=time.monotonic()-t
        t=time.monotonic();enhanced,rej2=dil.restore(mr['words'],mm);ert=time.monotonic()-t
        length=len(audio)/SR;results=[('baseline',base,bt,{})];views={'native':dict(family='native',seconds=0.,words=raw['conditioned'],turns=turns,cores=[(0.,length)])}
        for k,wd,extra in [('dilated',words,pt+vt+rd['seconds']+rt),('multi-dilated',enhanced,pt+es['totalSeconds']+mt+mr['seconds']+ert)]:
            t=time.monotonic();out,_,stats=local_merge(base,wd,turns,cores,False);ft=time.monotonic()-t
            results.append((k,out,bt+extra+ft,stats));views[k]=dict(family='packed',seconds=extra,words=wd,turns=turns,cores=cores)
            # Evaluate only a model fitted without ANY copy of this
            # recording. No reference is used by speaker features.
            if cv:
                from speaker139 import candidates,apply
                tick=time.monotonic();a=candidates(out,turns,{'native':views['native'],k:views[k]})
                mdl=(np.array(cv['mean']),np.array(cv['scale']),np.array(cv['coefficients']))
                for mode,lim in [('balanced',(.70,.55,.16)),('recall',(.57,.46,.10))]:
                    out2,s2=apply(out,a,mdl,*lim)
                    results.append((k+'-'+mode,out2,bt+extra+ft+time.monotonic()-tick,s2))
        for k,out,secs,stats in results:
            print('MULTISOURCE143_RESULT',json.dumps(dict(case=name,variant=k,metrics=overlap_metrics(ref,out,turns),seconds=secs,speed=length/secs,fusion=stats,enhancement=es,planning=ps,virtual=vs)),flush=True)
        emit(make(name,ref,base,turns,views,bt,length))
        voice_trial(name,fmt,audio,ref,model,(raw,base,bt))
if __name__=='__main__':
    test()
    if '--test' in sys.argv:raise SystemExit(0)
    from fixtures import DIR
    from meeting_fixed import prepare
    import maptask
    cv=json.loads((ROOT/'engine123'/'speaker143-cv.json').read_text());fmt=os.environ['TM_INT_FORMAT']
    cases=[('AMI-'+n,lambda n=n,s=s:prepare(n,DIR,s,120)) for n,s in (('ES2004a',780),('ES2011a',730),('ES2009a',1130))]
    cases += [('MapTask-'+c[0],lambda c=c:maptask.prepare(c,DIR,APP/'models'/'fixture-lab')) for c in maptask.DEV]
    failed=0
    with tempfile.TemporaryDirectory() as d:
        model=core.embedding_model(Path(d))
        for name,prepare_case in cases:
            try:
                ref=prepare_case()
                with wave.open(str(DIR/'meeting.wav'),'rb') as f:
                    assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,SR,2)
                    audio=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(np.float32)/32768
                assert name not in cv[name]['trainingCases']
                trial(name,fmt,audio,ref,model,cv[name])
            except Exception as e:
                failed+=1;print('MULTISOURCE143_FAILURE',name,type(e).__name__,str(e)[:500],flush=True)
                import traceback;traceback.print_exc()
    if failed:raise SystemExit(f'{failed} incomplete benchmark cases')
