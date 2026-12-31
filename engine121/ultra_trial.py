"""Same-runner paired FP32 / INT8 test. No native word times assumed."""
from pathlib import Path
import sys,os,json,time,wave,tempfile,subprocess
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/p) for p in ("engine121","engine120","engine119","engine118","engine114","prior/speech")]+[str(APP/"engine"),str(APP)]
from fixtures import DIR
from measure import run,edits,tokens
from meeting_fast import prepare
from rapid_qa import ready
from scipy.optimize import linear_sum_assignment
import numpy as np
from scoring import overlapping,reference_rows
def cpwer(ref,segments):
    a=sorted({w[3] for w in ref});b=sorted({s["speaker"] for s in segments})
    x=[tokens(" ".join(w[2] for w in ref if w[3]==n)) for n in a]
    y=[tokens(" ".join(s["text"] for s in sorted(segments,key=lambda z:z["start"]) if s["speaker"]==n)) for n in b]
    N=max(len(x),len(y));reference=sum(map(len,x));x += [[]]*(N-len(x));y += [[]]*(N-len(y))
    cost=np.array([[edits(i,j) for j in y] for i in x]);i,j=linear_sum_assignment(cost)
    return dict(reference=reference,errors=int(cost[i,j].sum()),cpwer=round(100*cost[i,j].sum()/reference,2),speakers=len(b))
exe=ROOT/"engine120/conditioned/target/release/threadmark-conditioned-lab.exe"
folder=APP/"models"/"ultra121"
diar=folder/"nemotron-3-diarization/nemotron3_diar_v3.onnx"
def measure(path,ref):
    start=time.monotonic()
    with wave.open(str(DIR/"meeting.wav"),"rb") as f:
        assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,16000,2)
        samples=np.frombuffer(f.readframes(f.getnframes()),dtype="<i2").astype("<f4")/32768
    length=len(samples)/16000
    with tempfile.TemporaryDirectory() as d:
        inp=Path(d)/"input.pcm";out=Path(d)/"output.json";inp.write_bytes(samples.tobytes())
        p=subprocess.run([exe,path,diar,inp,out],stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,timeout=600)
        if p.returncode:raise RuntimeError("engine exit "+str(p.returncode)+": "+p.stderr.decode("utf8","replace")[-400:])
        data=json.loads(out.read_text())
    segs=data["segments"];assert segs and all(0<=s["start"]<=s["end"]<=length+.5 for s in segs)
    seconds=time.monotonic()-start;reftext=tokens(" ".join(w[2] for w in ref))
    return dict(seconds=round(seconds,3),speed=round(length/seconds,3),modelLoadSeconds=data["modelLoadSeconds"],cp=cpwer(ref,segs),
                segmentOrderedWER=round(100*edits(reftext,tokens(" ".join(s["text"] for s in sorted(segs,key=lambda s:s["start"]))))/len(reftext),2))
ready()
for i,name in enumerate(("ES2004a","ES2011a","ES2009a")):
    ref=prepare(name,DIR,"balanced")
    doc,baseline=run("12.0",loc="meeting",lang="en",n=0,model="rapid",flags=("--detail","efficient"))
    result={}
    for label in (("fp32","int8") if i%2==0 else ("int8","fp32")):
        path=folder/("multitalker-parakeet-ultra" if label=="fp32" else "ultra-int8")
        try:result[label]=measure(path,ref)
        except Exception as e:result[label]={"failure":str(e)[:450]}
    print("ULTRA121",json.dumps(dict(case=name,baseline=baseline,baselineCP=cpwer(ref,doc["segments"]),overlapWords=sum(overlapping(reference_rows(ref))),**result)),flush=True)
