"""Evaluate a stronger, compact English first pass only; no product speed claim."""
from pathlib import Path
import sys,os,json,time,wave,tempfile,urllib.request,hashlib,subprocess
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/p) for p in ("engine121","engine120","engine119","engine118","engine114","prior/speech")]+[str(APP/"engine"),str(APP)]
from fixtures import DIR
from meeting_fast import prepare
from rapid_qa import ready
from measure import run,edits,tokens
from specialist import fetch
from scoring import reference_rows,overlapping
import numpy as np
import maptask
REPO="damgoe/parakeet-ultra-onnx-int8"
# Immutable expected digests from conversion's model card; verify even if
# repository HEAD changes. No code from the model repository is executed.
FILES={"encoder-model.int8.onnx":(613755857,"8c90ee35914460976acbde4ab501e06629bc9232eb79fdb15c9c21eca21e1194"),
       "decoder_joint-model.int8.onnx":(18199501,"35e51d8f3fef4013d6b655af5d39fce3e20c1fc13af3304297c2902601b9f8f3"),
       "vocab.txt":(93939,"d58544679ea4bc6ac563d1f545eb7d474bd6cfa467f0a6e2c1dc1c7d37e3c35d")}
def models(folder):
    folder.mkdir(parents=True,exist_ok=True)
    with urllib.request.urlopen(f"https://huggingface.co/api/models/{REPO}?blobs=true",timeout=60) as r:revision=json.load(r)["sha"]
    assert len(revision)==40
    for name,(size,sha) in FILES.items():
        f=folder/name
        def good(p):
            if not p.exists() or p.stat().st_size!=size:return False
            with p.open("rb") as h:return hashlib.file_digest(h,"sha256").hexdigest()==sha
        if not good(f):
            tmp=f.with_suffix(f.suffix+".partial");fetch(f"https://huggingface.co/{REPO}/resolve/{revision}/{name}",tmp)
            assert good(tmp),name;tmp.replace(f)
        print("DRAFT121_MODEL",revision,name,size,sha,flush=True)
    return folder
def seam(windows):
    out=[];pending=[];previous=None;conflicts=0
    for w in windows:
        a,b=w["left"],w["right"];words=w["words"]
        if tokens(" ".join(q["text"] for q in words))!=tokens(w["text"]):raise ValueError("word timestamps lose lexical tokens")
        if any(not a-.05<=q["start"]<=q["end"]<=b+.5 for q in words):raise ValueError("invalid native word time")
        if previous is None:pending=words
        else:
            center=(a+previous)/2
            candidates=[]
            for i,x in enumerate(pending):
                if not a<=x["start"]<=previous or not tokens(x["text"]):continue
                for j,y in enumerate(words):
                    if tokens(x["text"])==tokens(y["text"]) and abs(x["start"]-y["start"])<=.35:
                        candidates.append((abs(x["start"]-center),abs(x["start"]-y["start"]),i,j))
            if candidates:
                _,_,i,j=min(candidates);out+=pending[:i];pending=words[j:]
            else:
                conflicts+=1;out += [x for x in pending if x["start"]<center];pending=[x for x in words if x["start"]>=center]
        previous=b
    out+=pending
    return out,conflicts
def candidate(folder,ref,width):
    exe=ROOT/"engine121/ultra_draft/target/release/threadmark-ultra-draft-lab.exe"
    start=time.monotonic()
    with wave.open(str(DIR/"meeting.wav"),"rb") as f:
        assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,16000,2)
        audio=np.frombuffer(f.readframes(f.getnframes()),dtype="<i2").astype("<f4")/32768
    with tempfile.TemporaryDirectory() as d:
        pcm=Path(d)/"input.pcm";out=Path(d)/"output.json";pcm.write_bytes(audio.tobytes())
        p=subprocess.run([exe,folder,pcm,str(width),out],stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,timeout=600)
        if p.returncode:raise RuntimeError("first pass error "+str(p.returncode)+" "+p.stderr.decode("utf8","replace")[-400:])
        data=json.loads(out.read_text())
    words,conflicts=seam(data["windows"]);elapsed=time.monotonic()-start
    reftext=tokens(" ".join(w[2] for w in ref));hyp=tokens(" ".join(w["text"] for w in words));e=edits(reftext,hyp)
    return dict(width=width,seconds=round(elapsed,3),speed=round(len(audio)/16000/elapsed,3),reference=len(reftext),edits=e,wer=round(100*e/len(reftext),2),
                words=len(hyp),seamConflicts=conflicts,nativeSeconds=data["nativeSeconds"],modelLoadSeconds=data["modelLoadSeconds"],scope="recognition-only; no diarization or queue")
folder=models(APP/"models"/"ultra-draft-lab")
ready()
if os.environ["QA_CASE"]=="ami":
    cases=[("AMI-"+n,lambda n=n:prepare(n,DIR,"balanced")) for n in ("ES2004a","ES2011a","ES2009a")]
else:
    cases=[("MapTask-"+c[0],lambda c=c:maptask.prepare(c,DIR,APP/"models"/"fixture-lab")) for c in maptask.DEV]
for name,prep in cases:
    ref=prep()
    doc,base=run("12.0",loc="meeting",lang="en",n=0,model="rapid",flags=("--detail","efficient"))
    trials=[]
    for width in (24,125):
        try:trials.append(candidate(folder,ref,width))
        except Exception as e:trials.append(dict(width=width,error=str(e)[:450]))
    print("DRAFT121",json.dumps(dict(case=name,baseline=base,overlapWords=sum(overlapping(reference_rows(ref))),drafts=trials)),flush=True)
