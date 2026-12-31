"""Research ceiling on actual close microphones, not a shared-mic product claim.
Score all four human speaker streams; use permutation only for offline scoring.
"""
from pathlib import Path
import sys,os,json,time,wave,tempfile
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/'engine120'),str(ROOT/'engine119'),str(ROOT/'engine118'),str(ROOT/'engine114'),str(ROOT/'prior/speech'),str(APP/'engine'),str(APP)]
from fixtures import DIR
from meeting_fixed import prepare
from meeting_fast import ROOT as URL,grab,header,fetch
from rapid_qa import ready
from measure import run,edits
from rapid_backend import RapidModel,AlignmentError
from model_cache import prepare as models
from zipformer import prepare as zip_prepare,load,readings
from scoring import tokens,reference_rows
from speech_language import configure
from transcription_overlap import join_windows
from audit_speech import detect_speech
from scipy.optimize import linear_sum_assignment
import numpy as np
name=os.environ["QA_CASE"];start=360;length=180
ref=prepare(name,DIR,start,length);ready()
_,base=run("11.9 shared mic",loc="meeting",lang="en",n=0,model="rapid",flags=("--detail","efficient"))
raw=[]
with tempfile.TemporaryDirectory() as t:
    for i in range(4):
        url="https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/"+name+"/audio/"+name+f".Headset-{i}.wav"
        try:
            offset,size=header(grab(url,0,65535));assert 32000*(start+length)<=size
            data=grab(url,offset+32000*start,offset+32000*(start+length)-1)
        except (OSError,ValueError,AssertionError):
            dest=Path(t)/f"{i}.wav";fetch(url,dest)
            with wave.open(str(dest),"rb") as f:
                assert f.getframerate()==16000 and f.getnchannels()==1 and f.getsampwidth()==2
                f.setpos(16000*start);data=f.readframes(length*16000)
        assert len(data)==length*32000
        raw.append(np.frombuffer(data,dtype="<i2").astype("f4")/32768)
cache=APP/"models";zpath=zip_prepare(cache);paths=models(cache,"rapid",1,lambda *_:None)
configure("en","rapid")
# Independent real microphone channels: no annotation-derived activity or speaker gates.
def channel_gate(raw):
    stacked=np.stack(raw).reshape(4,-1,160)
    energy=np.sqrt(np.mean(stacked**2,axis=2))
    peak=np.maximum(energy.max(axis=0),.001)
    # Do not hard-zero any channel or infer who spoke. Attenuate relatively
    # distant bleed only; allow multiple nearfield channels at the same time.
    weights=np.clip(energy/(peak[None,:]*.38),.14,1.)
    smooth=np.stack([np.convolve(w,np.ones(11)/11,mode="same") for w in weights])
    return [(x*np.repeat(g,160)).astype("f4") for x,g in zip(raw,smooth)]
def native(x,m):
    words=[];prev=[];previous=None;activity=detect_speech(x,padding=0)
    for left in range(0,length,17):
        right=min(length,left+20)
        clip=x[left*16000:right*16000]
        try:rows=m._shift(m._read(clip),left)
        except AlignmentError:rows=m._shift(m._shorter(clip),left)
        if previous is not None:
            a,b,_=join_windows(prev,rows,left,previous,activity)
            words+=a;prev=b
        else:prev=rows
        previous=right
        if right>=length:break
    return tokens(" ".join(w["text"] for w in words+prev))
def fast(x,m):
    rows=[]
    for left in range(0,length,17):
        right=min(length,left+20);r=readings(m,x[left*16000:right*16000],left)
        lo=left+1.5 if left else 0;hi=right-1.5 if right<length else length
        rows.extend(w for w,t in r if lo<=t<hi)
        if right>=length:break
    return tokens(" ".join(rows))
# Ground truth accessed only after recognition, to map anonymous mic output.
for model_name,reader,path in [("zipformer",fast,zpath),("rapidt",native,paths["rapid"])]:
    for policy,signals in [("raw",raw),("bleed-attenuated",channel_gate(raw))]:
        t=time.monotonic();m=load(path) if model_name=="zipformer" else RapidModel(path,2)
        outputs=[reader(x,m) for x in signals]
        seconds=time.monotonic()-t;del m
        refs=[tokens(" ".join(w[2] for w in ref if w[3]==ch)) for ch in "ABCD"]
        cost=np.asarray([[edits(r,h) for h in outputs] for r in refs])
        i,j=linear_sum_assignment(cost)
        count=sum(map(len,refs));error=int(cost[i,j].sum())
        print("HEADSET120",json.dumps(dict(case=name,model=model_name,policy=policy,scope="4 close microphones, recognition only, oracle channel permutation, not mono",
              mono=base,seconds=round(seconds,3),speed=round(length/seconds,3),rawErrors=error,reference=count,wer=round(100*error/count,2),
              perSpeaker=[dict(reference=len(refs[a]),words=len(outputs[b]),errors=int(cost[a,b])) for a,b in zip(i,j)])),flush=True)
