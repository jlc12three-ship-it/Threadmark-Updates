"""Pinned, experimental speaker-conditioned recognition; never alter installed version."""
from pathlib import Path
import sys,os,json,time,wave,tempfile,urllib.request,hashlib,subprocess
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/'engine120'),str(ROOT/'engine119'),str(ROOT/'engine118'),str(ROOT/'engine114'),str(ROOT/'prior/speech'),str(APP/'engine'),str(APP)]
from fixtures import DIR
from meeting_fast import prepare
from rapid_qa import ready
from measure import run,edits,tokens
from specialist import fetch
from scipy.optimize import linear_sum_assignment
import numpy as np
repo="altunenes/parakeet-rs";rev="c0b45070b59cbd8f7a17ed623c6c51486a899d1c"
files=["multitalker-parakeet-ultra/"+n for n in ("encoder-model.onnx","encoder-model.onnx.data","decoder_joint-model.onnx","vocab.txt")]+["nemotron-3-diarization/nemotron3_diar_v3.onnx"]
folder=APP/"models"/"conditioned-lab";folder.mkdir(parents=True,exist_ok=True)
with urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true",timeout=60) as r:meta=json.load(r)
assert meta["sha"]==rev
assets={row["rfilename"]:row for row in meta["siblings"]}
for name in files:
    row=assets[name];dest=folder/name;dest.parent.mkdir(exist_ok=True)
    size=row["size"];assert 0<size<3_000_000_000
    def good(f):
        if not f.exists() or f.stat().st_size!=size:return False
        if row.get("lfs"):
            with f.open("rb") as h:return hashlib.file_digest(h,"sha256").hexdigest()==row["lfs"]["sha256"]
        return hashlib.sha1(b"blob "+str(size).encode()+b"\0"+f.read_bytes()).hexdigest()==row["blobId"]
    if not good(dest):
        partial=dest.with_suffix(dest.suffix+".partial")
        fetch(f"https://huggingface.co/{repo}/resolve/{rev}/{name}",partial)
        assert good(partial),name;partial.replace(dest)
    print("CONDITIONED_FILE",name,size,flush=True)
def cpwer(ref,segs):
    names=sorted({w[3] for w in ref})
    other=sorted({str(s["speaker"]) for s in segs})
    refwords=[tokens(" ".join(w[2] for w in ref if w[3]==n)) for n in names]
    hypwords=[tokens(" ".join(s["text"] for s in sorted(segs,key=lambda z:z["start"]) if str(s["speaker"])==n)) for n in other]
    n=max(len(refwords),len(hypwords));count=sum(map(len,refwords))
    refwords += [[]]*(n-len(refwords));hypwords += [[]]*(n-len(hypwords))
    cost=np.asarray([[edits(x,y) for y in hypwords] for x in refwords])
    i,j=linear_sum_assignment(cost)
    return dict(errors=int(cost[i,j].sum()),reference=count,cpwer=round(100*cost[i,j].sum()/max(1,count),2),speakers=len(other))
exe=ROOT/"engine120/conditioned/target/release/threadmark-conditioned-lab.exe"
ready()
for case,name in (("easy","ES2004a"),("hard","ES2011a"),("fresh","ES2009a")):
    ref=prepare(name,DIR,"balanced")
    doc,base=run("11.9",loc="meeting",lang="en",n=0,model="rapid",flags=("--detail","efficient"))
    with wave.open(str(DIR/"meeting.wav"),"rb") as f:
        assert f.getnchannels()==1 and f.getframerate()==16000 and f.getsampwidth()==2
        audio=np.frombuffer(f.readframes(f.getnframes()),dtype="<i2").astype("<f4")/32768
    with tempfile.TemporaryDirectory() as t:
        pcm=Path(t)/"input.pcm";dest=Path(t)/"output.json";pcm.write_bytes(audio.tobytes())
        start=time.monotonic()
        p=subprocess.run([exe,folder/"multitalker-parakeet-ultra",folder/files[-1],pcm,dest],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=900)
        if p.returncode:raise RuntimeError("conditioned runtime failed: "+str(p.returncode))
        elapsed=time.monotonic()-start
        out=json.loads(dest.read_text())
    segs=out["segments"];assert segs and all(0<=s["start"]<=s["end"]<=120.5 for s in segs)
    reference=tokens(" ".join(w[2] for w in ref))
    # Segment-ordered lexical comparison is secondary to cpWER; no fabricated word times.
    hypothesis=tokens(" ".join(s["text"] for s in sorted(segs,key=lambda z:z["start"])))
    print("CONDITIONED120",json.dumps(dict(case=case,baseline=base,baselineCP=cpwer(ref,doc["segments"]),candidateCP=cpwer(ref,segs),
                    segmentOrderedWER=round(100*edits(reference,hypothesis)/len(reference),2),seconds=round(elapsed,3),
                    inferenceSeconds=out["seconds"],modelLoadSeconds=out["modelLoadSeconds"],speed=round(120/elapsed,3),
                    scope="external experimental speaker-conditioned model; segment timestamps only; not Threadmark release")),flush=True)
