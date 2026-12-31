"""Diagnostic using real synchronized per-speaker microphones.
Mixed-mono remains the qualification input. Per-channel and reference-gated
metrics are diagnostic only; do not market them as mono pipeline accuracy.
"""
from pathlib import Path
import sys,os,time,wave,tempfile,subprocess,json,hashlib,math,urllib.request
from collections import defaultdict
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/p) for p in ("engine123","engine122","engine121","engine120","engine118")]
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import stft,istft,resample_poly
from math import gcd
from meeting_fixed import prepare
from meeting_fast import grab,header
from scoring import reference_rows,overlapping
from fusion import doc
from lattice import key,mid
from eval_score import score
import maptask
SR=16000;OFFICIAL="https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/"
def load_wave(path):
    with wave.open(str(path),"rb") as f:
        assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,SR,2)
        return np.frombuffer(f.readframes(f.getnframes()),dtype="<i2").astype(np.float32)/32768.
def headset(meeting,start,length,ch,temp):
    url=OFFICIAL+meeting+"/audio/"+meeting+f".Headset-{ch}.wav"
    try:
        pos,size=header(grab(url,0,65535));assert SR*2*(start+length)<=size
        raw=grab(url,pos+SR*2*start,pos+SR*2*(start+length)-1)
        transport="range"
    except (OSError,ValueError,AssertionError):
        p=temp/f"h{ch}.wav"
        with urllib.request.urlopen(url,timeout=90) as r,p.open("wb") as f:
            size=int(r.headers.get("Content-Length",0))
            if size>180_000_000:raise ValueError("official headset file unexpectedly large")
            received=0
            while True:
                buf=r.read(1024*1024)
                if not buf:break
                received+=len(buf)
                if received>180_000_000:raise ValueError("headset response too large")
                f.write(buf)
        with wave.open(str(p),"rb") as f:
            assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,SR,2)
            f.setpos(start*SR);raw=f.readframes(length*SR)
        p.unlink();transport="full"
    assert len(raw)==length*SR*2
    print("CHANNEL123_SOURCE",meeting,ch,transport,hashlib.sha256(raw).hexdigest(),flush=True)
    return np.frombuffer(raw,dtype="<i2").astype(np.float32)/32768.
def map_channels(case,temp):
    name,start,length=case;p=temp/"stereo.wav"
    from draft_assets import fetch
    fetch(maptask.ROOT+"signals/dialogues/"+name+".mix.wav",p)
    with wave.open(str(p),"rb") as f:
        rate=f.getframerate();assert f.getnchannels()==2 and f.getsampwidth()==2
        f.setpos(rate*start);raw=f.readframes(rate*length)
    audio=np.frombuffer(raw,dtype="<i2").astype(np.float32).reshape(-1,2).T/32768.
    g=gcd(rate,SR);audio=resample_poly(audio,SR//g,rate//g,axis=1).astype(np.float32)
    assert audio.shape==(2,SR*length);p.unlink()
    print("CHANNEL123_SOURCE",name,"originalStereo",hashlib.sha256(raw).hexdigest(),flush=True)
    return audio
def spatial_inverse(x):
    # Acoustic-only conservative multichannel cross-talk compensation.
    # A strongly dominant physical microphone supplies a regression anchor.
    # If no anchor for a channel or geometry is degenerate, do not activate.
    n,length=x.shape
    if n not in (2,4):raise ValueError("unsupported diagnostic microphone count")
    f,t,z=stft(x,fs=SR,nperseg=512,noverlap=384,boundary="zeros",padded=True,axis=-1)
    power=np.mean(np.abs(z)**2,axis=1)
    anchors=[]
    for k in range(n):
        other=np.max(np.delete(power,k,axis=0),axis=0)
        level=max(1e-10,float(np.percentile(power[k],80))*.02)
        anchors.append((power[k]>=4*other)&(power[k]>=level))
    count=[int(a.sum()) for a in anchors]
    if min(count)<50:return None,dict(applied=False,reason="insufficient exclusive microphone energy",anchorFrames=count)
    h=np.broadcast_to(np.eye(n,dtype=np.complex64),(z.shape[1],n,n)).copy()
    for src,keep in enumerate(anchors):
        a=z[src][:,keep]
        denom=np.sum(np.abs(a)**2,axis=1)
        ridge=max(1e-12,float(np.median(denom))*.03)
        for dst in range(n):
            if dst==src:continue
            b=z[dst][:,keep]
            q=np.sum(b*np.conj(a),axis=1)/(denom+ridge)
            mag=np.abs(q);q=q*np.minimum(1.,.65/np.maximum(mag,1e-9))
            h[:,dst,src]=q*.85
    cond=np.linalg.cond(h)
    good=np.isfinite(cond)&(cond<4.)
    if good.mean()<.8:return None,dict(applied=False,reason="unstable microphone inversion",anchorFrames=count)
    separated=z.transpose(1,0,2).copy()
    separated[good]=np.linalg.solve(h[good],separated[good])
    _,out=istft(separated.transpose(1,0,2),fs=SR,nperseg=512,noverlap=384,input_onesided=True,boundary=True,time_axis=-1,freq_axis=-2)
    out=np.asarray(out[:,:length],dtype=np.float32)
    assert out.shape==x.shape and np.all(np.isfinite(out))
    # No aggressive gate, time stretch, or speaker deletion.
    return out,dict(applied=True,anchorFrames=count,conditionedFrequencyFraction=float(good.mean()),medianCondition=float(np.median(cond)))
def tests():
    rng=np.random.default_rng(3);a=rng.normal(0,.05,SR*4).astype(np.float32);b=rng.normal(0,.05,SR*4).astype(np.float32)
    a[2*SR:]=0;b[:SR]=0
    mix=np.stack([a+.23*b,b+.18*a]);out,r=spatial_inverse(mix)
    assert r["applied"] and out.shape==mix.shape
    truth=np.stack([a,b]);assert np.mean((out-truth)**2)<np.mean((mix-truth)**2)
    assert spatial_inverse(np.stack([a,a]))[0] is None
    print("CHANNEL123_TESTS_PASS",flush=True)
def read_group(model,audio,temp,tag):
    start=time.monotonic();paths=[]
    for k,x in enumerate(audio):
        p=temp/f"{tag}-{k}.pcm";x.astype("<f4").tofile(p);paths.append(p)
    exe=ROOT/"engine123/hybrid/target/release/voice_reads.exe";out=temp/f"{tag}.json"
    run=subprocess.run([exe,model,out,*paths],stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,timeout=900)
    if run.returncode:raise RuntimeError(run.stderr.decode("utf8","replace")[-300:])
    raw=json.loads(out.read_text());assert len(raw["results"])==len(paths)
    words=[];empty=[]
    for k,r in enumerate(raw["results"]):
        if not key(dict(text=r["text"])):empty.append(k)
        assert sum(len(key(w)) for w in r["words"])==len(key(dict(text=r["text"])))
        for w in r["words"]:
            assert 0<=w["start"]<=w["end"]<=r["duration"]+.5
            if key(w):words.append(dict(w,speaker=k))
    elapsed=time.monotonic()-start
    words.sort(key=lambda w:(w["start"],w["speaker"],w["end"]))
    return words,dict(elapsed=elapsed,modelLoadSeconds=raw["modelLoadSeconds"],nativeSeconds=raw["seconds"],emptyChannels=empty)
def time_matches(r,h,tol=.60):
    by=defaultdict(list);hyp=defaultdict(list)
    for ix,(t,a,b,s) in r:by[t].append((a,ix))
    for w in h:
        for t in key(w):hyp[t].append(w["start"])
    matches=set()
    for t,values in by.items():
        a=sorted(values);b=sorted(hyp[t]);i=j=0
        while i<len(a) and j<len(b):
            v,k=a[i];u=b[j]
            if u<v-tol:j+=1
            elif v<u-tol:i+=1
            else:matches.add(k);i+=1;j+=1
    return matches
def diagnostics(ref,words):
    rows=reference_rows(ref);labels=sorted({x[3] for x in rows});channels=sorted({w["speaker"] for w in words})
    overlap=overlapping(rows)
    matrix=np.zeros((len(labels),len(channels)),dtype=int)
    cache={}
    for i,label in enumerate(labels):
        r=[(j,x) for j,x in enumerate(rows) if x[3]==label]
        for k,ch in enumerate(channels):
            h=[w for w in words if w["speaker"]==ch];z=time_matches(r,h)
            cache[(i,k)]=z;matrix[i,k]=len(z)
    mapping={};matched=set()
    if matrix.size:
        a,b=linear_sum_assignment(matrix,maximize=True)
        for i,k in zip(a,b):
            if matrix[i,k]>0:mapping[channels[k]]=labels[i];matched.update(cache[(i,k)])
    # Reference-word activity oracle only AFTER inference. It removes
    # possible microphone leakage outside known speaker word intervals;
    # this is deliberately not a production estimate or WER gate.
    filtered=[]
    for w in words:
        who=mapping.get(w["speaker"])
        if who is not None and any(s==who and a-.15<=mid(w)<=b+.15 for _,a,b,s in rows):filtered.append(w)
    result=dict(raw=score(ref,doc(words,[])),referenceActivityOracle=score(ref,doc(filtered,[])),matchedTimeLexical=len(matched),
                referenceWords=len(rows),overlapReference=sum(overlap),overlapMatched=sum(overlap[k] for k in matched),
                assignedChannels=len(mapping),filteredWordCount=sum(len(key(w)) for w in filtered))
    # Per-channel results tied to the optimal diagnostic mapping, anonymous.
    result["channelWER"]=[score([x for x in ref if x[3]==label],doc([w for w in words if w["speaker"]==ch],[]))["wer"] for ch,label in sorted(mapping.items())]
    return result
if __name__=="__main__":
    tests();family=os.environ["QA_CASE"];model=Path(os.environ["TM_DRAFT_DIR"]).resolve()
    cases=[("ES2004a",780,120),("ES2011a",730,120),("ES2009a",1130,120)] if family=="ami" else maptask.DEV
    failures=0
    with tempfile.TemporaryDirectory() as d:
        root=Path(d)
        for case in cases:
            name,start,length=case
            try:
                with tempfile.TemporaryDirectory(dir=root) as td:
                    temp=Path(td)
                    ref=prepare(name,temp,start,length) if family=="ami" else maptask.prepare(case,temp,root/"cache")
                    mix=load_wave(temp/"meeting.wav")
                    ch=np.stack([headset(name,start,length,k,temp) for k in range(4)]) if family=="ami" else map_channels(case,temp)
                    # Native mono and physical channels are separate actual reads.
                    mw,mt=read_group(model,mix[None,:],temp,"mix")
                    baseline=score(ref,doc(mw,[]))
                    raw,rt=read_group(model,ch,temp,"raw");result=diagnostics(ref,raw)
                    start_sep=time.monotonic();clean,info=spatial_inverse(ch);sep=time.monotonic()-start_sep
                    clean_result=None;clean_time=None
                    if clean is not None:
                        cw,clean_time=read_group(model,clean,temp,"clean")
                        clean_result=diagnostics(ref,cw)
                    print("CHANNEL123",json.dumps(dict(case=name,scope="diagnostic original synchronized physical microphones; not mixed-mono WER qualification",
                        mono=baseline,monoTiming=mt,raw=result,rawTiming=rt,spatial=info,spatialSeconds=sep,clean=clean_result,cleanTiming=clean_time)),flush=True)
            except Exception as e:
                failures+=1;print("CHANNEL123_FAILURE",name,type(e).__name__,str(e)[:350],flush=True)
    if failures:raise SystemExit(f"{failures} diagnostic fixtures failed")
