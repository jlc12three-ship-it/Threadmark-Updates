"""Research-only: reallocate native conditioned budget instead of stacking
an entire extra pass. Preselected policies run on all six development clips.
No reference is used for planning, skip decisions or transcript recovery.
"""
from pathlib import Path
import os,sys,time,json,tempfile,wave
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/p) for p in ("engine123","engine122","engine121","engine120","engine119","engine118","engine114","prior/speech")]+[str(APP/"engine"),str(APP)]
import numpy as np
from vox_trial import native_pipeline,SR
import rawpair124 as rawpair
import packed_target_plan as packing
from packed_trial125 import decode
from overlap124 import embedding_model
from powerchain_trial import fetch_local,session
from overlap_metrics124 import overlap_metrics
from local_overlap_fusion import local_merge

def prefill(fmt,audio,temp,budget,raw_activity):
    tick=time.monotonic()
    if raw_activity:os.environ["TM_RAW_ACTIVITY"]="1"
    try:r,_,_=native_pipeline(fmt,audio,temp,budget)
    finally:os.environ.pop("TM_RAW_ACTIVITY",None)
    return r,rawpair.fused(r["draft"],r["conditioned"],r["diarization"]),time.monotonic()-tick

def report(case,name,ref,words,turns,elapsed,length,**stats):
    print("REBALANCE127_RESULT",json.dumps(dict(case=case,variant=name,metrics=overlap_metrics(ref,words,turns),seconds=elapsed,speed=length/elapsed,**stats)),flush=True)

def candidate(case,fmt,audio,ref,power,embed):
    length=len(audio)/SR
    with tempfile.TemporaryDirectory() as d:
        temp=Path(d);raw,base,btime=prefill(fmt,audio,temp,.20,False)
        turns=raw["diarization"];cond=raw["conditioned"]
        report(case,"baseline20",ref,base,turns,btime,length)
        labels=sorted({q["speaker"] for q in turns})
        activity=packing.raster(turns,len(audio),labels)
        runs=packing.intervals(activity.sum(axis=0)>=2)
        cores=[(l*packing.FRAME/SR,min(length,r*packing.FRAME/SR)) for l,r in runs]
        overlap_seconds=sum(b-a for a,b in cores)
        tick=time.monotonic();out,_,stats=local_merge(base,cond,turns,cores,True)
        report(case,"native20-local",ref,out,turns,btime+time.monotonic()-tick,length,fusion=stats,detectedOverlap=overlap_seconds)
        if overlap_seconds<.75:
            for name in ("native08-pack22-local","native08-pack22-utterance","native12-pack16-utterance"):
                report(case,name,ref,base,turns,btime,length,skipped=True,detectedOverlap=overlap_seconds)
            return True
        failed=[]
        for budget,pack_budget,policies in ((.08,.22,("local","utterance")),(.12,.16,("utterance",))):
            try:
                p0,b0,t0=prefill(fmt,audio,temp,budget,True)
                t=p0["diarization"];draft=p0["draft"];tick=time.monotonic()
                if len({q["speaker"] for q in t})>=3:
                    repaired,repair=rawpair.refine(power,embed,audio,t,draft,p0.get("rawActivity10ms"))
                else:repaired=t;repair=dict(skippedTwoSpeaker=True)
                rtime=time.monotonic()-tick
                for policy in policies:
                    tick=time.monotonic();p,stats=packing.plan(audio,repaired,b0,pack_budget,context=policy);pt=time.monotonic()-tick
                    mode="primed" if len({q["speaker"] for q in repaired})>=3 else "hard"
                    r=decode(fmt,audio,p,temp,mode)
                    cores=[(a/SR,b/SR) for pack in p["packs"] for piece in pack["pieces"] for a,b in piece["cores"]]
                    tick=time.monotonic();out,alts,fusion=local_merge(b0,r["words"],repaired,cores,True)
                    elapsed=t0+rtime+pt+r["seconds"]+time.monotonic()-tick
                    name=f"native{round(budget*100):02d}-pack{round(pack_budget*100):02d}-{policy}"
                    report(case,name,ref,out,repaired,elapsed,length,mode=mode,prefillSeconds=t0,repairSeconds=rtime,planningSeconds=pt,decodeSeconds=r["seconds"],decodedAudioSeconds=r["decodedSeconds"],plan=stats,repair=repair,fusion=fusion)
            except Exception as e:failed.append(budget);print("REBALANCE127_FAILURE",case,budget,type(e).__name__,str(e)[:400],flush=True)
        return not failed

if __name__=="__main__":
    from fixtures import DIR
    from meeting_fixed import prepare
    import maptask
    family=os.environ["QA_CASE"];fmt=os.environ["TM_INT_FORMAT"]
    cases=[("AMI-"+n,lambda n=n,s=s:prepare(n,DIR,s,120)) for n,s in (("ES2004a",780),("ES2011a",730),("ES2009a",1130))] if family=="ami" else [("MapTask-"+c[0],lambda c=c:maptask.prepare(c,DIR,APP/"models"/"fixture-lab")) for c in maptask.DEV]
    with tempfile.TemporaryDirectory() as d:
        folder=Path(d);model=embedding_model(folder);power=session(fetch_local(folder));failed=0
        for name,prep in cases:
            try:
                ref=prep()
                with wave.open(str(DIR/"meeting.wav"),"rb") as f:
                    assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,SR,2)
                    audio=np.frombuffer(f.readframes(f.getnframes()),dtype="<i2").astype(np.float32)/32768
                if not candidate(name,fmt,audio,ref,power,model):failed+=1
            except Exception as e:failed+=1;print("REBALANCE127_CASE_FAILURE",name,type(e).__name__,str(e)[:500],flush=True)
        if failed:raise SystemExit(f"{failed} incomplete benchmark cases")
