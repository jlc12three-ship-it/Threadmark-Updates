"""Enrollment-conditioned neural isolation on bounded true overlap.
Same actual source windows and exact clock as posterior control. No external
API inference, user recordings, or generated text. Upstream model downloaded
only to isolated runner, with pinned revision and verified ONNX hashes.
"""
from pathlib import Path
import sys,os,time,tempfile,wave,json,importlib.util,urllib.request,hashlib
from collections import Counter
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/p) for p in ('engine123','engine122','engine121','engine120','engine119','engine118','engine114','prior/speech')]+[str(APP/'engine'),str(APP)]
import numpy as np
from scipy.ndimage import uniform_filter1d
import packed_target_plan as packing
import adaptive_dilation148 as dil
from posterior158 import checked
from posterior_mask_fast162 import prepare
from lattice import key,mid
from local_overlap_fusion import local_merge
from overlap_metrics124 import overlap_metrics
import sequence147 as seq
import speaker139 as sp
SR=packing.SR;FRAME=packing.FRAME
REV='e5799ee4a33539658cc349a6d1b063694e382e87'
MODEL=ROOT/'engine123/isolator-model167'
FILES={'int8/step.onnx':(30_000_000,'4606031f88b4c7105dc7cba0383b3f90f8051ae1314cf28effa898ad08c495f6'),
'int8/enroll.onnx':(5_000_000,'7858950a3dc18d03cda7d637837818a0654ff7517e354dbb12862e54636f4b6b'),
'int8/config.json':(20_000,'a539c74d68bd75c724864c6cf7462c6e65e6baa69feb1848bab975b33fa95b0f'),'voice_isolator/onnx_stream.py':(60_000,'7006fc06cf3a0a376d59fcfd2ab6ebba8aeae3539541982184c2f15896dce481'),'LICENSE':(30_000,'cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30')}
def provision():
    for path,(limit,expected) in FILES.items():
        dst=MODEL/path;dst.parent.mkdir(parents=True,exist_ok=True);sha=hashlib.sha256();n=0
        with urllib.request.urlopen('https://huggingface.co/Scicom-intl/voice-isolator-cpu/resolve/'+REV+'/'+path,timeout=90) as r,dst.open('wb') as f:
            while chunk:=r.read(1024*1024):
                n+=len(chunk)
                if n>limit:raise ValueError('asset size limit: '+path)
                sha.update(chunk);f.write(chunk)
        assert n>0 and (expected is None or sha.hexdigest()==expected),'asset verification: '+path
        print('ISOLATOR167_ASSET',path,n,sha.hexdigest(),flush=True)
    c=json.loads((MODEL/'int8/config.json').read_text())
    assert c['step_file']=='step.onnx' and c['enroll_file']=='enroll.onnx' and c['win']==320 and c['hop']==160 and c['params']==22149376
    print('ISOLATOR167_ASSET_TESTS_PASS',flush=True)
def runtime():
    spec=importlib.util.spec_from_file_location('isolator_runtime167',MODEL/'voice_isolator/onnx_stream.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def enrollment(audio,turns,base,raw):
    labels=sorted({q['speaker'] for q in turns})
    p=checked(raw,len(audio),turns);m=packing.raster(turns,len(audio),labels);n=m.shape[1];co=m.sum(axis=0)
    pp=np.pad(p,((0,max(0,2*n-len(p))),(0,0)))[:2*n].reshape(n,2,p.shape[1]).mean(axis=1)
    energy=np.mean(np.pad(audio,(0,n*FRAME-len(audio))).reshape(n,FRAME)**2,axis=1)
    out={}
    for i,who in enumerate(labels):
        own=m[i]&(co==1);other=np.max(np.delete(pp,who,axis=1),axis=1)
        words=[w for w in base if w.get('speaker')==who and key(w)]
        proposals=[]
        for l,r in packing.intervals(own):
            l+=6;r-=6
            if r-l<30:continue
            for a in range(l,r-29,15):
                b=min(r,a+150)
                if b-a<30:continue
                pc=float(pp[a:b,who].mean());bg=float(other[a:b].mean());level=float(energy[a:b].mean())
                wc=sum(len(key(w)) for w in words if a*FRAME/SR<=mid(w)<b*FRAME/SR)
                if pc<.65 or bg>.25 or level<1e-7 or wc<max(1,(b-a)//45):continue
                rank=(pc-bg)*np.log1p(level*10000.)*(.5+.5*(b-a)/150)
                proposals.append((rank,a,b))
        # Prefer one contiguous 3s enrollment. Otherwise concatenate only
        # verified, disjoint own-speaker excerpts to >=2s.
        full=[q for q in proposals if q[2]-q[1]==150]
        if full:
            _,a,b=max(full);chunks=[audio[a*FRAME:b*FRAME]]
        else:
            spans=[];chunks=[];count=0
            for _,a,b in sorted(proposals,reverse=True):
                if any(min(b,y)>max(a,x) for x,y in spans):continue
                b=min(b,a+150-count)
                if b-a<20:continue
                spans.append((a,b));chunks.append(audio[a*FRAME:b*FRAME]);count+=b-a
                if count>=150:break
        if chunks and sum(map(len,chunks))>=2*SR:out[who]=np.concatenate(chunks)[:3*SR].astype(np.float32)
    return labels,m,out
def delayed(stream,x):
    delay=int(stream.delay);hop=int(stream.hop)
    assert delay==hop==160 and len(x)>0
    # One true algorithmic-lookahead flush, plus rounding; restore exact
    # original source clock. No time content is added to the transcript.
    pad=delay+(-len(x))%hop
    y=np.asarray(stream.push(np.pad(x,(0,pad))),np.float32)
    assert y.ndim==1 and len(y)==len(x)+pad and np.isfinite(y).all()
    return y[delay:delay+len(x)]
def unit(v):
    v=np.asarray(v,dtype=float).ravel();n=np.linalg.norm(v)
    if not np.isfinite(v).all() or n<1e-8:raise ValueError('invalid embedding')
    return v/n
def mask_section(m,l,r):
    return m[:,np.minimum(m.shape[1]-1,np.arange(l,r)//FRAME)]
def isolate(audio,turns,base,raw,wav,v,maps,mod):
    labels,m,enrolled=enrollment(audio,turns,base,raw);stats=Counter(enrolledSpeakers=len(enrolled));out=wav.copy()
    if len(enrolled)<2:return out,[],dict(stats)
    mod.load_model.cache_clear()
    def stream():return mod.OnnxStream(MODEL/'int8',num_threads=1,live_enroll=False,gate=None,max_frames=16)
    probe=stream();anchors={who:unit(probe.embed(x)) for who,x in enrolled.items()};probe.close()
    accepted=[]
    for q in maps:
        who=q['speaker']
        if who not in enrolled:stats['noEnrollment']+=1;continue
        l,r=q['source'];vl,vr=q['virtual'];i=labels.index(who)
        lm=mask_section(m,l,r);co=lm[i]&(lm.sum(axis=0)>=2);own=lm[i]&(lm.sum(axis=0)==1);opp=(~lm[i])&(lm.sum(axis=0)==1)
        core=np.zeros(r-l,bool)
        for a,b in q['cores']:core[a-l:b-l]=True
        keep=core&co
        if keep.sum()<.16*SR:stats['tooShort']+=1;continue
        competitors=[s for j,s in enumerate(labels) if j!=i and s in enrolled and (lm[j]&keep).sum()>=.06*SR]
        if not competitors:stats['noCompetitorEnrollment']+=1;continue
        x=audio[l:r];s=stream()
        try:
            s.set_enrollment(enrolled[who]);y=delayed(s,x)
            stats['attempted']+=1;stats['isolationSamples']+=len(x)
            if np.allclose(x,y,atol=1e-7,rtol=1e-5) or float(np.mean(y[keep]**2))<1e-8:stats['silenceOrBypass']+=1;continue
            # Evaluate target identity only over actual target-active audio,
            # with a minimum amount of evidence. Reject ambiguous crosstalk.
            samples=y[lm[i]&(core|own)]
            if len(samples)<.40*SR:stats['tooLittleVoice']+=1;continue
            z=unit(s.embed(samples[:3*SR]));target=float(z@anchors[who]);other=max(float(z@anchors[j]) for j in competitors)
            if target<.20 or target-other<.025:stats['identityAmbiguous']+=1;continue
            if own.sum()>=.12*SR and opp.sum()>=.12*SR:
                def ratio(mask):return (float(np.mean(y[mask]**2))+1e-9)/(float(np.mean(x[mask]**2))+1e-9)
                a,b=ratio(own),ratio(opp)
                if a<.08 or a<1.25*b:stats['isolationUnverified']+=1;continue
            if own.sum()>=.12*SR:
                gain=np.sqrt((float(np.mean(x[own]**2))+1e-9)/(float(np.mean(y[own]**2))+1e-9));y=y*float(np.clip(gain,.65,1.8))
            # Replace only co-active core samples; true exclusive context
            # and primer remain the original recording. Smooth within mask.
            weight=.85*uniform_filter1d(keep.astype(np.float32),size=int(.035*SR))*keep
            mixed=x*(1-weight)+np.clip(y,-1.,1.)*weight
            local=dict(window=[0,r-l],cores=[[a-l,b-l] for a,b in q['cores']])
            enhanced,edges=dil.warp(mixed,dil.shape(local))
            assert len(enhanced)==vr-vl and [[a+l,b+l,c,d] for a,b,c,d in edges]==q['edges']
            out[vl:vr]=enhanced;accepted.extend((a/SR,b/SR,who) for a,b in q['cores'])
            stats['accepted']+=1;stats['enhancedSamples']+=int(keep.sum())
        finally:s.close()
    return out,accepted,dict(stats)
def test():
    class Fake:
        delay=hop=160
        def push(self,x):return np.r_[np.zeros(self.delay,np.float32),x[:-self.delay]]
    a=np.arange(371,dtype=np.float32);assert np.array_equal(delayed(Fake(),a),a)
    assert np.allclose(unit([3.,4.]),[.6,.8])
    print('ISOLATOR167_TESTS_PASS',flush=True)
def mdl(c):return tuple(np.asarray(c[k]) for k in ('mean','scale','coefficients'))
def select(base,turns,views,cv,scv):
    a=seq.candidate_actions(base,turns,views);out,s=seq.apply(base,turns,a,seq.probabilities(mdl(scv),a),.30,.70)
    out,ss=sp.apply(out,sp.candidates(out,turns,views),mdl(cv),.57,.46,.10)
    return out,dict(sequence=s,speaker=ss)
def trial(name,fmt,audio,ref,cv,scv,mod,index):
    from vox_trial import native_pipeline
    from rawpair124 import fused
    from risk_recheck144 import Worker
    duration=len(audio)/SR
    def score(variant,out,seconds,detail):
        print('ISOLATOR167_RESULT',json.dumps(dict(case=name,variant=variant,metrics=overlap_metrics(ref,out,turns),seconds=seconds,speed=duration/seconds,details=detail)),flush=True)
    with tempfile.TemporaryDirectory() as d:
        folder=Path(d);tick=time.monotonic();prior=os.environ.get('TM_RAW_ACTIVITY');os.environ['TM_RAW_ACTIVITY']='1'
        try:raw,_,_=native_pipeline(fmt,audio,folder,.20)
        finally:
            if prior is None:os.environ.pop('TM_RAW_ACTIVITY',None)
            else:os.environ['TM_RAW_ACTIVITY']=prior
        turns=raw['diarization'];base=fused(raw['draft'],raw['conditioned'],turns);bt=time.monotonic()-tick
        score('native',base,bt,{})
        tick=time.monotonic();p,ps=packing.plan(audio,turns,base,.36);wav,v,maps,vs=dil.virtual(audio,p);cores=[(a/SR,b/SR) for q in maps for a,b in q['cores']]
        mask=prepare(raw,len(audio),turns,v,maps);pt=time.monotonic()-tick
        tick=time.monotonic();enhanced,accepted,stats=isolate(audio,turns,base,raw,wav,v,maps,mod);it=time.monotonic()-tick
        native=dict(family='native',seconds=0.,words=raw['conditioned'],turns=turns,cores=[(0.,duration)])
        reads={};modes=['posterior','isolated']
        if index%2:modes.reverse()
        with Worker(fmt,folder,'packed_worker158') as worker:
            for route in modes:
                tick=time.monotonic();rd=worker.read(enhanced if route=='isolated' else wav,v,mode='posterior');wd,_=dil.restore(rd['words'],maps)
                reads[route]=dict(words=wd,time=time.monotonic()-tick)
        fixed=bt+pt+worker.boot+worker.closeSeconds
        for mode in modes:
            tick=time.monotonic();rd=reads[mode];merged,_,fs=local_merge(base,rd['words'],turns,cores,False)
            views={'native':native,'packed':dict(family='packed',seconds=rd['time'],words=rd['words'],turns=turns,cores=cores)}
            out,s=select(merged,turns,views,cv,scv)
            score(mode+'-frozen',out,fixed+rd['time']+(it if mode=='isolated' else 0)+time.monotonic()-tick,dict(s,isolation=stats,isolationSeconds=it))
        if accepted:
            tick=time.monotonic();a=reads['posterior']['words'];b=[w for w in reads['isolated']['words'] if any(w['speaker']==s and l<=mid(w)<r for l,r,s in accepted)]
            nw,_,_=local_merge(base,a,turns,cores,False);ec=[(l,r) for l,r,_ in accepted];nw,_,_=local_merge(nw,b,turns,ec,False)
            views={'native':native,'packed':dict(family='packed',seconds=reads['posterior']['time'],words=a,turns=turns,cores=cores),'isolated':dict(family='packed',seconds=reads['isolated']['time'],words=b,turns=turns,cores=ec)}
            out,s=select(nw,turns,views,cv,scv)
            score('isolated-fusion',out,fixed+reads['posterior']['time']+it+reads['isolated']['time']+time.monotonic()-tick,dict(s,isolation=stats,isolationSeconds=it))
        else:
            tick=time.monotonic();rd=reads['posterior'];merged,_,_=local_merge(base,rd['words'],turns,cores,False);out,s=select(merged,turns,{'native':native,'packed':dict(family='packed',seconds=rd['time'],words=rd['words'],turns=turns,cores=cores)},cv,scv)
            score('isolated-fusion',out,fixed+rd['time']+it+time.monotonic()-tick,dict(s,isolation=stats,isolationSeconds=it))
if __name__=='__main__':
    test()
    if '--test' in sys.argv:raise SystemExit(0)
    if '--provision' in sys.argv:provision();raise SystemExit(0)
    from fixtures import DIR
    from meeting_fixed import prepare as fixture
    import maptask
    cv=json.loads((ROOT/'engine123/speaker143-cv.json').read_text());scv=json.loads((ROOT/'engine123/sequence147-cv.json').read_text());fmt=os.environ['TM_INT_FORMAT'];mod=runtime();failed=0
    cases=[('AMI-'+n,lambda n=n,s=s:fixture(n,DIR,s,120)) for n,s in (('ES2004a',780),('ES2011a',730),('ES2009a',1130))]+[('MapTask-'+c[0],lambda c=c:maptask.prepare(c,DIR,APP/'models'/'fixture-lab')) for c in maptask.DEV]
    for i,(name,prep) in enumerate(cases):
        try:
            ref=prep()
            with wave.open(str(DIR/'meeting.wav'),'rb') as f:
                assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,SR,2);audio=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(np.float32)/32768
            assert name not in cv[name]['trainingCases'] and name not in scv[name]['trainingCases']
            trial(name,fmt,audio,ref,cv[name],scv[name],mod,i)
        except Exception as e:failed+=1;print('ISOLATOR167_FAILURE',name,type(e).__name__,str(e)[:220],flush=True);import traceback;traceback.print_exc()
    if failed:raise SystemExit(f'{failed} incomplete benchmark cases')

