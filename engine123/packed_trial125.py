"""Paired development-only recovery bench; one common immutable baseline.
Each decoder's measured cost is included independently. Combined views are
only a diagnostic ceiling, not an automatic result or a speed claim.
"""
from pathlib import Path
import os,sys,time,json,tempfile,subprocess,wave
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/p) for p in ("engine123","engine122","engine121","engine120","engine119","engine118","engine114","prior/speech")]+[str(APP/"engine"),str(APP)]
import numpy as np
import rawpair124 as rawpair
import packed_target_plan as packing
import overlap124 as overlap
from overlap_metrics124 import overlap_metrics
from local_overlap_fusion import local_merge
from evidence124 import make,emit,ceiling
from vox_trial import native_pipeline,SR
from lattice import key
from speaker_path import assign
from powerchain_trial import fetch_local,session

def decode(fmt,audio,p,temp,mode):
    if not p["packs"]:return dict(words=[],seconds=0.,decodedSeconds=0.,discarded=0)
    model=APP/"models/ultra121"/("ultra-u8" if fmt=="unsigned" else "ultra-int8")
    pcm=temp/"packed.pcm";data=temp/"packed.json";out=temp/"packed-out.json"
    audio.astype("<f4").tofile(pcm);data.write_text(json.dumps(p))
    exe=ROOT/"engine123/hybrid/target/release/packed_targets.exe"
    tick=time.monotonic();r=subprocess.run([exe,model,pcm,data,out,mode],stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,timeout=900)
    if r.returncode:raise RuntimeError(r.stderr.decode("utf8","replace")[-400:])
    q=json.loads(out.read_text());q["seconds"]=time.monotonic()-tick
    if q["decodedSeconds"]>sum(v["reservedSamples"] for v in p["packs"])/SR+.001:raise ValueError("decoder exceeded reserve")
    return q

def candidate(case,fmt,audio,ref,power,embed,sep):
    length=len(audio)/SR
    with tempfile.TemporaryDirectory() as d:
        temp=Path(d);tick=time.monotonic()
        os.environ["TM_RAW_ACTIVITY"]="1"
        try:raw,draft_model,_=native_pipeline(fmt,audio,temp,.20)
        finally:os.environ.pop("TM_RAW_ACTIVITY",None)
        draft=raw["draft"];turns=raw["diarization"];cond=raw["conditioned"]
        base=rawpair.fused(draft,cond,turns);primary,_=assign(draft,turns,[])
        btime=time.monotonic()-tick;bm=overlap_metrics(ref,base,turns)
        print("PACKED125_BASE",json.dumps(dict(case=case,metrics=bm,seconds=btime,speed=length/btime)),flush=True)
        views={};failures=[];results=[]
        native_cores=raw.get("coreIntervals",[])
        # Native baseline read evidence is retained for diagnostic available
        # token coverage only; it costs no additional time above baseline.
        views["native"]=dict(family="native",seconds=0.,words=cond,turns=turns,cores=[(0.,length)])
        def evaluate(name,family,words,activity,cores,extra):
            views[name]=dict(family=family,seconds=extra,words=words,turns=activity,cores=cores)
            for mode in ("additive","anchored"):
                t=time.monotonic()
                final,alternatives,stats=local_merge(base,words,activity,cores,mode=="anchored")
                elapsed=btime+extra+time.monotonic()-t
                result=dict(case=case,variant=name+"-"+mode,metrics=overlap_metrics(ref,final,activity),
                            seconds=elapsed,speed=length/elapsed,decodedWords=len(words),fusion=stats,alternatives=len(alternatives))
                results.append(result);print("PACKED125_RESULT",json.dumps(result),flush=True)
        tick=time.monotonic()
        repaired,repair=rawpair.refine(power,embed,audio,turns,draft,raw.get("rawActivity10ms"))
        refine=time.monotonic()-tick
        try:
            t=time.monotonic();p,stats=rawpair.plan(repaired,len(audio),words=base);w,_=rawpair.conditional(fmt,audio,p,temp,2)
            extra=refine+time.monotonic()-t
            evaluate("direct","conditioned",w,repaired,[(a/SR,b/SR) for a,b in p["cores"]],extra)
            print("PACKED125_DIRECT_PLAN",json.dumps(dict(case=case,**stats,repair=repair)),flush=True)
        except Exception as e:failures.append("direct");print("PACKED125_FAILURE",case,"direct",type(e).__name__,str(e)[:400],flush=True)
        t=time.monotonic();p,stats=packing.plan(audio,repaired,base,.40);plan_time=time.monotonic()-t
        cores=[(a/SR,b/SR) for pack in p["packs"] for piece in pack["pieces"] for a,b in piece["cores"]]
        print("PACKED125_PLAN",json.dumps(dict(case=case,**stats,planningSeconds=plan_time)),flush=True)
        for mode in ("hard","primed","soft-primed"):
            try:
                r=decode(fmt,audio,p,temp,mode)
                evaluate("packed-"+mode,"packed",r["words"],repaired,cores,refine+plan_time+r["seconds"])
                print("PACKED125_DECODE",json.dumps(dict(case=case,mode=mode,decodedSeconds=r["decodedSeconds"],discarded=r["discarded"])),flush=True)
            except Exception as e:failures.append(mode);print("PACKED125_FAILURE",case,mode,type(e).__name__,str(e)[:400],flush=True)
        for family,separator in (("adaptive",None),("tasnet",sep)):
            try:
                t=time.monotonic();items,windows,stats=overlap.sources(embed,separator,family,audio,turns,primary,temp)
                reads,_=overlap.packed_read(draft_model,items,temp)
                retained=overlap.retain(reads,windows,turns)
                extra=time.monotonic()-t
                cores=[(w["coreStart"]/SR,w["coreEnd"]/SR) for w in windows]
                evaluate(family,family,retained,turns,cores,extra)
                print("PACKED125_SEPARATOR",json.dumps(dict(case=case,family=family,rawWords=len(reads),retained=len(retained),**stats)),flush=True)
            except Exception as e:failures.append(family);print("PACKED125_FAILURE",case,family,type(e).__name__,str(e)[:400],flush=True)
        e=make(case,ref,base,turns,views,btime,length)
        emit(e);print("PACKED125_CEILING",json.dumps(dict(case=case,**ceiling(e,list(views)),views=list(views),failed=failures)),flush=True)
        return not failures

if __name__=="__main__":
    from fixtures import DIR
    from meeting_fixed import prepare
    import maptask
    family=os.environ["QA_CASE"];fmt=os.environ["TM_INT_FORMAT"]
    cases=[("AMI-"+n,lambda n=n,s=s:prepare(n,DIR,s,120)) for n,s in (("ES2004a",780),("ES2011a",730),("ES2009a",1130))] if family=="ami" else [("MapTask-"+c[0],lambda c=c:maptask.prepare(c,DIR,APP/"models"/"fixture-lab")) for c in maptask.DEV]
    with tempfile.TemporaryDirectory() as d:
        folder=Path(d);model=overlap.embedding_model(folder);power=session(fetch_local(folder))
        import onnxruntime as ort
        opts=ort.SessionOptions();opts.intra_op_num_threads=2;opts.inter_op_num_threads=1
        sep=ort.InferenceSession(str(overlap.get_model(folder,"tasnet")),opts,providers=["CPUExecutionProvider"])
        failed=0
        for name,prep in cases:
            try:
                ref=prep()
                with wave.open(str(DIR/"meeting.wav"),"rb") as f:
                    assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,SR,2)
                    audio=np.frombuffer(f.readframes(f.getnframes()),dtype="<i2").astype(np.float32)/32768
                if not candidate(name,fmt,audio,ref,power,model,sep):failed+=1
            except Exception as e:failed+=1;print("PACKED125_CASE_FAILURE",name,type(e).__name__,str(e)[:500],flush=True)
        if failed:raise SystemExit(f"{failed} incomplete benchmark cases")
