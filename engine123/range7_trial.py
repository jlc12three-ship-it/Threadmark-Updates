"""Paired native actual ASR with/without count-gated local speaker repair."""
from pathlib import Path
import sys,os,json,time,wave,tempfile,subprocess
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/p) for p in ("engine123","engine122","engine121","engine120","engine119","engine118","engine114","prior/speech")]+[str(APP/"engine"),str(APP)]
from fixtures import DIR
from measure import tokens
from meeting_fixed import prepare
from fusion import doc
from lattice import lattice,key
from speaker_path import assign
from consensus import residual_recovery
from eval_score import score
from powerchain_trial import fetch_local
import numpy as np,maptask
def candidate(fmt,ref,path,repair,budget):
    folder=APP/"models/ultra121";draft=APP/"models"/({"unsigned":"ultra-draft-u8","signed":"ultra-draft-lab","range7":"ultra-draft-range7"}[fmt])
    cond=folder/({"unsigned":"ultra-u8","signed":"ultra-int8","range7":"ultra-range7"}[fmt])
    exe=ROOT/"engine123/hybrid/target/release/threadmark-hybrid-risk-lab.exe";tick=time.monotonic()
    with wave.open(str(DIR/"meeting.wav"),"rb") as f:
        assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,16000,2)
        audio=np.frombuffer(f.readframes(f.getnframes()),dtype="<i2").astype("<f4")/32768
    length=len(audio)/16000
    with tempfile.TemporaryDirectory() as d:
        pcm=Path(d)/"pcm";out=Path(d)/"out.json";pcm.write_bytes(audio.tobytes())
        cmd=[exe,draft,cond,folder/"nemotron-3-diarization/nemotron3_diar_v3.onnx",pcm,out,str(budget),"coverage"]
        if repair:cmd.extend([sys.executable,ROOT/"engine123/repair_sidecar.py",path])
        p=subprocess.run(cmd,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,timeout=900)
        if p.returncode:raise RuntimeError("native runtime "+str(p.returncode)+" "+p.stderr.decode("utf8","replace")[-450:])
        raw=json.loads(out.read_text())
    native=time.monotonic()-tick
    assert tokens(raw["draftText"]) and tokens(" ".join(x["text"] for x in raw["draft"]))==tokens(raw["draftText"])
    assert raw["decodeSeconds"]<=length*budget+.001
    assert raw["repairApplied"]==(repair and raw["detectedSpeakers"]>=3)
    turns=raw["diarization"];d=raw["draft"];c=raw["conditioned"]
    variants=[]
    for mode in ("lattice","residual"):
        t=time.monotonic()
        if any(key(w) for w in c):
            output,_,_=lattice(d,c,turns,False)
            output,_=assign(output,turns,c)
            if mode=="residual":
                output,_,_=residual_recovery(output,c,turns)
                output,_=assign(output,turns,c)
        else:output,_=assign(d,turns,[])
        elapsed=native+time.monotonic()-t
        variants.append(dict(mode=mode,score=score(ref,doc(output,turns)),seconds=round(elapsed,3),speed=round(length/elapsed,3)))
    return dict(format=fmt,repair=repair,applied=raw["repairApplied"],repairSeconds=raw["repairSeconds"],budget=budget,
        detectedSpeakers=raw["detectedSpeakers"],decodeSeconds=raw["decodeSeconds"],conditionedWords=len(c),nativeSeconds=native,variants=variants)
if __name__=="__main__":
    with tempfile.TemporaryDirectory() as temp:
        model=None;family=os.environ["QA_CASE"];fmt=os.environ["TM_INT_FORMAT"]
        cases=[("AMI-"+n,lambda n=n,s=s:prepare(n,DIR,s,120)) for n,s in (("ES2004a",780),("ES2011a",730),("ES2009a",1130))] if family=="ami" else [("MapTask-"+c[0],lambda c=c:maptask.prepare(c,DIR,APP/"models"/"fixture-lab")) for c in maptask.DEV]
        failed=0
        for i,(name,prep) in enumerate(cases):
            try:ref=prep()
            except Exception as e:failed+=1;print("RANGE7123_FAILURE",name,"fixture",str(e)[:250],flush=True);continue
            trials=[]
            for variant in ((fmt,"range7") if i%2==0 else ("range7",fmt)):
                try:trials.append(candidate(variant,ref,model,False,.20))
                except Exception as e:failed+=1;trials.append(dict(format=variant,error=str(e)[:500]))
            print("RANGE7123",json.dumps(dict(case=name,trials=trials,scope="paired reduced-range signed integer versus supported existing path; native coverage ASR no queue, development")),flush=True)
        if failed:raise SystemExit(f"{failed} research cases failed")
