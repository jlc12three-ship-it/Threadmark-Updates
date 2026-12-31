"""Bounded recording-local target-voice primer experiment. No reference
input to enrollment, ranking, masks or fusion. Original timestamps retained."""
from pathlib import Path
import os,sys,time,json,tempfile,subprocess,wave
from collections import defaultdict
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/p) for p in ("engine123","engine122","engine121","engine120","engine119","engine118","engine114","prior/speech")]+[str(APP/"engine"),str(APP)]
import numpy as np
from vox_trial import native_pipeline,mask,intervals,SR,FRAME
from lattice import key,mid
from speaker_path import assign
from pair124 import refine,fused
from overlap124 import overlap_metrics,embedding_model
from powerchain_trial import fetch_local,session
HOP=1280;PRIME=16*HOP;GUARD=5*HOP
def choose(audio,turns,words,budget=.50):
    labels=sorted({x["speaker"] for x in turns});m=mask(turns,len(audio),labels)
    count=m.sum(axis=0);energy=np.mean(np.pad(audio,(0,m.shape[1]*FRAME-len(audio))).reshape(-1,FRAME)**2,axis=1)
    proposals=[]
    for i,who in enumerate(labels):
        # Native exclusive continuous audio, plus 120ms guard before and
        # after. If no usable 1.28s primer, skip rather than invent identity.
        solo=m[i]&(count==1);anchors=[]
        for a,b in intervals(solo):
            a=int(a)+6;b=int(b)-6
            if (b-a)*FRAME<PRIME:continue
            for q in range(a,b-PRIME//FRAME+1,8):
                e=float(np.mean(energy[q:q+PRIME//FRAME]))
                if e>=1e-7:anchors.append((e,q*FRAME,q*FRAME+PRIME))
        if not anchors:continue
        for a,b in intervals(m[i]&(count>=2)):
            a=int(a);b=int(b)
            if b-a<4:continue
            while a<b:
                z=min(b,a+105);cl=a*FRAME;cr=min(len(audio),z*FRAME)
                l=max(0,cl-int(.72*SR));r=min(len(audio),cr+int(.72*SR))
                possible=[q for q in anchors if q[2]<=l-.2*SR or q[1]>=r+.2*SR]
                if possible:
                    # A local target with no competing lexical words is the
                    # best budget use; avoid spending time on already clear
                    # dominant speech. Use actual assigned token counts.
                    found=sum(1 for w in words if w.get("speaker")==who and cl/SR-.15<=mid(w)<cr/SR+.15 and key(w))
                    duration=(cr-cl)/SR;risk=duration/(.35+found)
                    _,pl,pr=max(possible,key=lambda q:q[0]/(1+abs((q[1]+q[2])/2-(l+r)/2)/(60*SR)))
                    runtime=(r-l+PRIME+GUARD)
                    proposals.append((risk/runtime,dict(speaker=int(who),window=[int(l),int(r)],core=[int(cl),int(cr)],primer=[int(pl),int(pr)]),runtime))
                a=z
    chosen=[];spent=0
    for score,j,cost in sorted(proposals,key=lambda z:-z[0]):
        if spent+cost>len(audio)*budget:continue
        l,r=j["core"]
        if any(q["speaker"]==j["speaker"] and min(r,q["core"][1])>max(l,q["core"][0]) for q in chosen):continue
        chosen.append(j);spent+=cost
    native_turns=[(int(max(0,round(t["start"]*SR))),int(min(len(audio),round(t["end"]*SR))),int(t["speaker"])) for t in turns if round(t["end"]*SR)>round(t["start"]*SR)]
    return dict(turns=native_turns,jobs=chosen),dict(proposals=len(proposals),jobs=len(chosen),chargedSeconds=spent/SR,coreSeconds=sum(j["core"][1]-j["core"][0] for j in chosen)/SR)
def decode(fmt,audio,plan,temp,mode):
    if not plan["jobs"]:return dict(words=[],seconds=0.,decodedSeconds=0.,rejectedPrimerOrClockTokens=0)
    folder=APP/"models/ultra121";model=folder/("ultra-u8" if fmt=="unsigned" else "ultra-int8")
    pcm=temp/"prime.pcm";data=temp/"prime.json";out=temp/"prime-out.json"
    pcm.write_bytes(audio.astype("<f4").tobytes());data.write_text(json.dumps(plan))
    exe=ROOT/"engine123/hybrid/target/release/primer_reads.exe";tick=time.monotonic()
    r=subprocess.run([exe,model,pcm,data,out,mode],stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,timeout=900)
    if r.returncode:raise RuntimeError(r.stderr.decode("utf8","replace")[-400:])
    q=json.loads(out.read_text());q["seconds"]=time.monotonic()-tick
    if q["decodedSeconds"]>len(audio)/SR*.5+.02:raise ValueError("real decoded seconds exceeded cap")
    assert all(0<=x["start"]<=x["end"]<=len(audio)/SR+.1 for x in q["words"])
    return q
def candidate(fmt,audio,ref,power,embedder):
    with tempfile.TemporaryDirectory() as d:
        temp=Path(d);tick=time.monotonic()
        native,_,_=native_pipeline(fmt,audio,temp,0.)
        original=native["diarization"];draft=native["draft"];primary,_=assign(draft,original,[])
        turns,repair=refine(power,embedder,audio,original,draft)
        plan,stats=choose(audio,turns,primary);prefill=time.monotonic()-tick
        results=[]
        for mode in ("hard","primed","soft-primed"):
            r=decode(fmt,audio,plan,temp,mode);t=time.monotonic();output=fused(draft,r["words"],turns)
            elapsed=prefill+r["seconds"]+time.monotonic()-t
            results.append(dict(mode=mode,metrics=overlap_metrics(ref,output,turns),seconds=elapsed,speed=len(audio)/SR/elapsed,
               conditionedWords=len(r["words"]),decodedSeconds=r["decodedSeconds"],rejectedPrimerOrClockTokens=r["rejectedPrimerOrClockTokens"]))
        return dict(draft=overlap_metrics(ref,primary,original),repair=repair,planning=stats,prefillSeconds=prefill,variants=results)
def test():
    x=np.ones(12*SR,dtype=np.float32)*.05
    turns=[dict(start=0.,end=3.,speaker=0),dict(start=3.,end=6.,speaker=1),dict(start=8.,end=10.,speaker=0),dict(start=8.9,end=9.4,speaker=1)]
    p,q=choose(x,turns,[],.8)
    assert p["jobs"] and all(j["primer"][1]<=j["window"][0] or j["primer"][0]>=j["window"][1] for j in p["jobs"])
    assert all(j["primer"][1]-j["primer"][0]==PRIME for j in p["jobs"])
    json.dumps(p)
    print("PRIMER124_PLAN_TESTS_PASS",flush=True)
if __name__=="__main__":
    test()
    from fixtures import DIR
    import maptask
    from meeting_fixed import prepare
    family=os.environ["QA_CASE"];fmt=os.environ["TM_INT_FORMAT"]
    cases=[("AMI-"+n,lambda n=n,s=s:prepare(n,DIR,s,120)) for n,s in (("ES2004a",780),("ES2011a",730),("ES2009a",1130))] if family=="ami" else [("MapTask-"+c[0],lambda c=c:maptask.prepare(c,DIR,APP/"models"/"fixture-lab")) for c in maptask.DEV]
    with tempfile.TemporaryDirectory() as d:
        folder=Path(d);model=embedding_model(folder);power=session(fetch_local(folder));failed=0
        for name,prep in cases:
            try:
                ref=prep()
                with wave.open(str(DIR/"meeting.wav"),"rb") as f:
                    assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,SR,2);audio=np.frombuffer(f.readframes(f.getnframes()),dtype="<i2").astype(np.float32)/32768
                r=candidate(fmt,audio,ref,power,model)
                print("PRIMER124",json.dumps(dict(case=name,scope="mixed mono real acoustic primer, fully removed from transcript; cold decoder, warm detector, no queue",**r)),flush=True)
            except Exception as e:failed+=1;print("PRIMER124_FAILURE",name,type(e).__name__,str(e)[:400],flush=True)
        if failed:raise SystemExit(f"{failed} failed primer research cases")
