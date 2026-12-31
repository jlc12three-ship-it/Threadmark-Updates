"""Reproducible fixed acoustic inputs, isolated diagnostic on each runner.
No speech or transcripts in logs. Empty is a failure, not a fast success."""
from pathlib import Path
import sys,os,json,time,wave,tempfile,subprocess,re,hashlib
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/p) for p in ("engine121","engine120","engine118")]
from meeting_fixed import prepare
from draft_assets import models
import numpy as np
import maptask
def tokens(s):return re.findall(r"[^\W_]+",s.casefold())
def edits(a,b):
    row=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        nextrow=[i]
        for j,y in enumerate(b,1):nextrow.append(min(row[j]+1,nextrow[-1]+1,row[j-1]+int(x!=y)))
        row=nextrow
    return row[-1]
def run(exe,model,pcm,out,level,threads,ref,length):
    tick=time.monotonic()
    p=subprocess.run([exe,model,pcm,out,str(level),str(threads)],stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,timeout=180)
    if p.returncode:raise RuntimeError("native failure "+str(p.returncode)+" "+p.stderr.decode("utf8","replace")[-300:])
    d=json.loads(out.read_text());elapsed=time.monotonic()-tick
    hyp=tokens(d["text"]);e=edits(ref,hyp)
    assert hyp==tokens(" ".join(w["text"] for w in d["words"]))
    return {k:v for k,v in d.items() if k not in ("words","text")}|dict(level=level,threads=threads,words=len(hyp),reference=len(ref),errors=e,wer=round(100*e/len(ref),2),speed=round(length/elapsed,3),emptyFailure=not bool(hyp),digest=hashlib.sha256(" ".join(hyp).encode()).hexdigest()[:20])
with tempfile.TemporaryDirectory() as tmp:
    p=Path(tmp);dest=p/"fixture";cache=p/"cache";exe=ROOT/"engine122/ort_probe/target/release/threadmark-ort-probe.exe"
    model=models(p/"model")
    for name,prep in [("AMI-ES2004a",lambda:prepare("ES2004a",dest,780,120)),("MapTask-q2nc1",lambda:maptask.prepare(maptask.DEV[0],dest,cache))]:
        rows=prep();ref=tokens(" ".join(w[2] for w in rows))
        with wave.open(str(dest/"meeting.wav"),"rb") as f:
            audio=np.frombuffer(f.readframes(f.getnframes()),dtype="<i2").astype("<f4")/32768
        pcm=p/"pcm";pcm.write_bytes(audio.tobytes())
        trials=[]
        for level,threads in ((3,2),(3,4),(3,1),(1,2),(3,4)):
            try:trials.append(run(exe,model,pcm,p/"out.json",level,threads,ref,len(audio)/16000))
            except Exception as e:trials.append(dict(level=level,threads=threads,error=str(e)[:400]))
        print("ORT122",json.dumps(dict(case=name,replica=os.environ.get("REPLICA"),audioHash=hashlib.sha256(pcm.read_bytes()).hexdigest(),rms=float(np.sqrt(np.mean(audio*audio))),trials=trials)),flush=True)
