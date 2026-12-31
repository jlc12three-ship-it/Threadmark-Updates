"""Enrollment-conditioned, budgeted target voice recovery on actual development mixtures.
No reference label, isolated reference channel or text enters enrollment, planning,
waveform separation or fusion. Select 3s of native exclusive activity per speaker.
"""
from pathlib import Path
import sys,os,time,wave,tempfile,subprocess,json,hashlib,math
from collections import defaultdict
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/p) for p in ("engine123","engine122","engine121","engine120","engine119","engine118","engine114","prior/speech")]+[str(APP/"engine"),str(APP)]
import numpy as np
from draft_assets import fetch
from lattice import lattice,key,mid,word_support
from speaker_path import assign
from consensus import residual_recovery
from fusion import doc
from eval_score import score
SR=16000;FRAME=320
ASSETS={
 "voxlock_enroll.onnx":"850ed19ec52ff80421e4746b0028647f36ffba4997ab776b5180c49bd948f41e",
 "voxlock_chunk_int8.onnx":"2d1716a0df324188ec43e134ec72ba22d8ae13a7f2ce3a976a81113db844a65a"
}
URL="https://github.com/arbazsiddiqui/voxlock/releases/download/sherpa-onnx-models-v2/"
def assets(folder):
    folder.mkdir(parents=True,exist_ok=True)
    for name,sha in ASSETS.items():
        dest=folder/name
        fetch(URL+name,dest)
        with dest.open("rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()==sha
        print("VOX123_ASSET",name,dest.stat().st_size,sha,flush=True)
    return folder
def mask(turns,length,labels):
    n=(length+FRAME-1)//FRAME
    t=(np.arange(n)*FRAME+FRAME/2)/SR
    out=np.zeros((len(labels),n),dtype=bool)
    for item in turns:
        if item["speaker"] in labels:
            out[labels.index(item["speaker"])]|=(t>=item["start"])&(t<item["end"])
    return out
def enrollment(audio,turns,words):
    labels=sorted({q["speaker"] for q in turns});m=mask(turns,len(audio),labels)
    x=np.pad(audio,(0,m.shape[1]*FRAME-len(audio))).reshape(-1,FRAME)
    energy=np.mean(x.astype(np.float64)**2,axis=1)
    result={};exclusive=(m.sum(axis=0)==1)
    for k,who in enumerate(labels):
        solo=m[k]&exclusive
        spans=np.flatnonzero(np.diff(np.r_[False,solo,False]))
        best=None
        for lo,hi in zip(spans[::2],spans[1::2]):
            # 3s actual exclusive speech, 160ms margin at each edge.
            for a in range(lo+8,hi-150-8+1,5):
                b=a+150;l=a*FRAME/SR;r=b*FRAME/SR
                # Require real lexical observations at this exclusive voice,
                # not merely a turn emitted from a noisy detector.
                wc=sum(len(key(w)) for w in words if l<=mid(w)<r)
                if wc<4:continue
                value=float(np.mean(energy[a:b]))
                if value<1e-7:continue
                if best is None or value>best[0]:best=(value,a,b)
        if best is not None:
            _,a,b=best;clip=audio[a*FRAME:b*FRAME].copy()
            if len(clip)==3*SR:result[who]=clip
    return labels,m,result
def intervals(m):
    e=np.flatnonzero(np.diff(np.r_[False,m,False]));return list(zip(e[::2],e[1::2]))
def windows(labels,m,enrolled,words,length,budget=.20):
    # 4 s target audio windows; account for each target's actual decoded
    # duration, not union across two speakers. No reference data.
    total=m.sum(axis=0);candidates=[]
    for k,who in enumerate(labels):
        if who not in enrolled:continue
        co=m[k]&(total>=2)
        for lo,hi in intervals(co):
            if hi-lo<5:continue
            center=(lo+hi)*FRAME//2
            a=max(0,min(length-4*SR,center-2*SR));b=min(length,a+4*SR)
            l=a//FRAME;r=min(len(total),(b+FRAME-1)//FRAME)
            ov=float(np.sum(co[l:r])*FRAME/SR)
            if ov<.12:continue
            # Prioritize unresolved second voices, then actual overlap mass.
            speech_words=sum(1 for w in words if w.get("speaker")==who and a/SR<=mid(w)<b/SR and key(w))
            other_words=sum(1 for w in words if w.get("speaker")!=who and a/SR<=mid(w)<b/SR and key(w))
            risk=ov*(1.0+.7*min(1.0,other_words/max(1,speech_words+other_words)))
            candidates.append((risk,a,b,who,ov))
    chosen=[];spent=0
    for risk,a,b,who,ov in sorted(candidates,key=lambda q:(-q[0],q[1],q[3])):
        if spent+b-a>length*budget+1e-6:continue
        if any(who==p[2] and min(b,p[1])>max(a,p[0]) for p in chosen):continue
        chosen.append((a,b,who));spent+=b-a
    return sorted(chosen,key=lambda q:(q[2],q[0])),dict(targetSeconds=spent/SR,enrolledSpeakers=len(enrolled),proposals=len(candidates),selected=len(chosen))
def write_wav(path,x):
    with wave.open(str(path),"wb") as f:
        f.setparams((1,2,SR,0,"NONE","not compressed"))
        f.writeframes(np.clip(np.rint(x*32768),-32768,32767).astype("<i2").tobytes())
def denoiser(folder,sample):
    import sherpa_onnx
    cfg=sherpa_onnx.OfflineSpeechDenoiserConfig(
        model=sherpa_onnx.OfflineSpeechDenoiserModelConfig(
            voxlock=sherpa_onnx.OfflineSpeechDenoiserVoxLockModelConfig(
                enroll_model=str(folder/"voxlock_enroll.onnx"),
                chunk_model=str(folder/"voxlock_chunk_int8.onnx"),
                voice_sample=str(sample)),num_threads=2,debug=False,provider="cpu"))
    assert cfg.validate(), "invalid VoxLock configuration"
    return sherpa_onnx.OfflineSpeechDenoiser(cfg)
def valid_waveform(out,inp):
    if out.ndim!=1 or len(out)!=len(inp) or not np.all(np.isfinite(out)):
        raise ValueError(f"invalid target waveform clock {out.shape} != {inp.shape}")
    if np.sqrt(np.mean(out.astype(np.float64)**2))<1e-5:return False
    # A denoiser that silently passed through unisolated overlapping audio
    # must not become a corroborating acoustic view.
    if np.allclose(out,inp,rtol=1e-5,atol=1e-7):return False
    return True
def extract(folder,audio,labels,m,enrolled,plan,temp):
    models={};results=[];failures=[];times=defaultdict(float)
    for a,b,who in plan:
        tick=time.monotonic()
        try:
            if who not in models:
                wav=temp/f"anchor-{who}.wav";write_wav(wav,enrolled[who])
                models[who]=denoiser(folder,wav)
            y=models[who].run(np.asarray(audio[a:b],dtype=np.float32),SR)
            if int(y.sample_rate)!=SR:raise ValueError("target extraction changed sample rate")
            out=np.asarray(y.samples,dtype=np.float32)
            if not valid_waveform(out,audio[a:b]):
                failures.append("silence or unchanged isolation");continue
            # Evaluate target-vs-nontarget exclusive attenuation when both
            # kinds of anchors are actually present in the window.
            k=labels.index(who);t=(np.arange(len(out))+a)//FRAME;t=np.minimum(t,m.shape[1]-1)
            solo=m[:,t].sum(axis=0)==1
            target=solo&m[k,t];other=solo&~m[k,t]
            margin=None
            if target.sum()>=.20*SR and other.sum()>=.20*SR:
                def gain(s):
                    return 10*math.log10((np.mean(out[s].astype(np.float64)**2)+1e-12)/(np.mean(audio[a:b][s].astype(np.float64)**2)+1e-12))
                margin=gain(target)-gain(other)
                if margin<2.:failures.append("target attenuation contrast too weak");continue
            p=temp/f"target-{len(results)}.pcm";out.astype("<f4").tofile(p)
            results.append(dict(path=p,start=a/SR,end=b/SR,speaker=who,margin=margin))
        except Exception as e:failures.append(type(e).__name__+":"+str(e)[:160])
        finally:times["isolationSeconds"]+=time.monotonic()-tick
    return results,failures,dict(times)
def native_read(model,items,temp):
    if not items:return [],0.
    start=time.monotonic();output=temp/"reads.json"
    exe=ROOT/"engine123/hybrid/target/release/voice_reads.exe"
    p=subprocess.run([exe,model,output,*[x["path"] for x in items]],stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,timeout=600)
    if p.returncode:raise RuntimeError(p.stderr.decode("utf8","replace")[-400:])
    rows=json.loads(output.read_text(encoding="utf-8"))["results"]
    assert len(rows)==len(items)
    out=[]
    for x,r in zip(items,rows):
        length=x["end"]-x["start"];who=x["speaker"]
        words=r["words"]
        assert sum(len(key(w)) for w in words)==len(key(dict(text=r["text"]))),"native lexical timestamps lost words"
        for w in words:
            if not 0<=w["start"]<=w["end"]<=length+.5:raise ValueError("native target word outside window")
            # Only interior observations, away from the isolation state and
            # recognition boundary. No arbitrary timestamp transformation.
            if mid(w)<.18 or mid(w)>length-.18 or not key(w):continue
            out.append(dict(w,start=w["start"]+x["start"],end=w["end"]+x["start"],speaker=who,margin=x["margin"]))
    return out,time.monotonic()-start
def acoustic_candidates(words,turns):
    accepted=[]
    for w in words:
        s=word_support(w,turns);who=w["speaker"]
        if s.get(who,0.)<.60 or not any(k!=who and v>=.18 for k,v in s.items()):continue
        accepted.append({k:v for k,v in w.items() if k!="margin"})
    return accepted
def native_pipeline(fmt,audio,temp,budget):
    folder=APP/"models/ultra121";draft=APP/"models"/("ultra-draft-u8" if fmt=="unsigned" else "ultra-draft-lab")
    cond=folder/("ultra-u8" if fmt=="unsigned" else "ultra-int8")
    exe=ROOT/"engine123/hybrid/target/release/threadmark-hybrid-risk-lab.exe";start=time.monotonic()
    pcm=temp/"pcm";out=temp/"native.json";audio.astype("<f4").tofile(pcm)
    p=subprocess.run([exe,draft,cond,folder/"nemotron-3-diarization/nemotron3_diar_v3.onnx",pcm,out,str(budget),"coverage"],
        stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,timeout=600)
    if p.returncode:raise RuntimeError(p.stderr.decode("utf8","replace")[-350:])
    raw=json.loads(out.read_text(encoding="utf-8"))
    if not key(dict(text=raw["draftText"])):raise ValueError("empty draft")
    assert sum(len(key(w)) for w in raw["draft"])==len(key(dict(text=raw["draftText"])))
    assert raw["decodeSeconds"]<=len(audio)/SR*budget+.001
    return raw,draft,time.monotonic()-start
def candidate(fmt,audio,ref,folder):
    length=len(audio)/SR
    with tempfile.TemporaryDirectory() as d:
        temp=Path(d);raw,draft_model,base_time=native_pipeline(fmt,audio,temp,.20)
        turns=raw["diarization"];dwords=raw["draft"];conditioned=raw["conditioned"]
        if any(key(w) for w in conditioned):
            t=time.monotonic();base,_,_=lattice(dwords,conditioned,turns,False);base,_=assign(base,turns,conditioned)
            base,_,_=residual_recovery(base,conditioned,turns);base,_=assign(base,turns,conditioned);base_time+=time.monotonic()-t
        else:
            t=time.monotonic();base,_=assign(dwords,turns,[]);base_time+=time.monotonic()-t
        baseline=score(ref,doc(base,turns))
    with tempfile.TemporaryDirectory() as d:
        temp=Path(d);tick=time.monotonic();raw,draft_model,primary_time=native_pipeline(fmt,audio,temp,0.0)
        turns=raw["diarization"];draft=raw["draft"];primary,_=assign(draft,turns,[])
        primary_elapsed=time.monotonic()-tick
        labels,m,enrolled=enrollment(audio,turns,primary);plan,stats=windows(labels,m,enrolled,primary,len(audio))
        isolated,failures,time_info=extract(folder,audio,labels,m,enrolled,plan,temp)
        target,read_time=native_read(draft_model,isolated,temp)
        target=acoustic_candidates(target,turns)
        processing=time.monotonic()-tick
        variants=[]
        for mode in ("lattice","residual"):
            t=time.monotonic()
            if any(key(w) for w in target):
                output,_,_=lattice(draft,target,turns,False);output,_=assign(output,turns,target)
                if mode=="residual":
                    output,_,_=residual_recovery(output,target,turns);output,_=assign(output,turns,target)
            else:output=primary
            elapsed=processing+time.monotonic()-t
            variants.append(dict(mode=mode,seconds=elapsed,speed=length/elapsed,score=score(ref,doc(output,turns))))
        return dict(base=baseline,baseSeconds=base_time,baseSpeed=length/base_time,draft=score(ref,doc(primary,turns)),draftSeconds=primary_elapsed,draftSpeed=length/primary_elapsed,
                    planning=stats,isolated=len(isolated),failures=failures,verificationFailure=bool(plan and (not isolated or not target)),targetWords=len(target),readsSeconds=read_time,**time_info,variants=variants)
def test():
    x=np.ones(10*SR,dtype=np.float32)*.1
    turns=[dict(start=0,end=3.8,speaker=0),dict(start=4,end=7.5,speaker=1),dict(start=7.6,end=9.8,speaker=0),dict(start=7.8,end=9.9,speaker=1)]
    words=[dict(text="word",start=t,end=t+.1,speaker=0 if t<4 else 1) for t in (.3,.7,1.1,1.5,2.,4.3,4.7,5.1,5.5,6.)]
    labels,m,e=enrollment(x,turns,words)
    assert set(e)=={0,1} and all(len(v)==3*SR for v in e.values())
    p,s=windows(labels,m,e,words,len(x),.4)
    assert len(p)==1 and s["targetSeconds"]<=4
    assert not valid_waveform(x,x)
    print("VOX123_TESTS_PASS",flush=True)
if __name__=="__main__":
    test()
    from fixtures import DIR
    from meeting_fixed import prepare
    import maptask
    family=os.environ["QA_CASE"];fmt=os.environ["TM_INT_FORMAT"]
    cases=[("AMI-"+n,lambda n=n,s=s:prepare(n,DIR,s,120)) for n,s in (("ES2004a",780),("ES2011a",730),("ES2009a",1130))] if family=="ami" else [("MapTask-"+c[0],lambda c=c:maptask.prepare(c,DIR,APP/"models"/"fixture-lab")) for c in maptask.DEV]
    with tempfile.TemporaryDirectory() as d:
        folder=assets(Path(d));failed=0
        for name,prep in cases:
            try:
                ref=prep()
                with wave.open(str(DIR/"meeting.wav"),"rb") as f:
                    assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,SR,2)
                    audio=np.frombuffer(f.readframes(f.getnframes()),dtype="<i2").astype(np.float32)/32768
                result=candidate(fmt,audio,ref,folder)
                print("VOX123",json.dumps(dict(case=name,scope="actual enrollment-conditioned target separation on source mono, bounded target-seconds, cold native pipeline, no queue",**result)),flush=True)
            except Exception as e:failed+=1;print("VOX123_FAILURE",name,type(e).__name__,str(e)[:350],flush=True)
        if failed:raise SystemExit(f"{failed} failed research cases")
