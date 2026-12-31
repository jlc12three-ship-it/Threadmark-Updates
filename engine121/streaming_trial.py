"""Isolated candidate versus released 12.0 on fixed real conversation excerpts."""
from pathlib import Path
import sys,os,json,time,wave,tempfile,urllib.request,hashlib,subprocess
from collections import Counter
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/p) for p in ("engine121","engine120","engine119","engine118","engine114","prior/speech")]+[str(APP/"engine"),str(APP)]
from fixtures import DIR
from meeting_fast import prepare
from rapid_qa import ready
from measure import run,edits,tokens
from specialist import fetch
from meeting_compare import matched_score
from scoring import reference_rows,hypothesis_rows,overlapping
from scipy.optimize import linear_sum_assignment
import numpy as np
import maptask

def assets(repo,rev,names,folder):
    folder.mkdir(parents=True,exist_ok=True)
    with urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true",timeout=60) as r:meta=json.load(r)
    assert meta["sha"]==rev
    files={row["rfilename"]:row for row in meta["siblings"]}
    result={}
    for name,local in names.items():
        row=files[name];dest=folder/local;size=row["size"]
        assert 0<size<1_000_000_000
        def good(f):
            if not f.exists() or f.stat().st_size!=size:return False
            if row.get("lfs"):
                with f.open("rb") as h:return hashlib.file_digest(h,"sha256").hexdigest()==row["lfs"]["sha256"]
            return hashlib.sha1(b"blob "+str(size).encode()+b"\0"+f.read_bytes()).hexdigest()==row["blobId"]
        if not good(dest):
            partial=dest.with_suffix(dest.suffix+".partial")
            fetch(f"https://huggingface.co/{repo}/resolve/{rev}/{name}",partial)
            assert good(partial),name;partial.replace(dest)
        result[name]=dest
        print("STREAM121_FILE",repo,rev,name,size,flush=True)
    return result

def cpwer(ref,doc):
    a=sorted({w[3] for w in ref});b=sorted({s["speaker"] for s in doc["segments"]})
    x=[tokens(" ".join(w[2] for w in ref if w[3]==n)) for n in a]
    y=[tokens(" ".join(s["text"] for s in doc["segments"] if s["speaker"]==n)) for n in b]
    n=max(len(x),len(y));reference=sum(map(len,x));x += [[]]*(n-len(x));y += [[]]*(n-len(y))
    cost=np.array([[edits(i,j) for j in y] for i in x]);i,j=linear_sum_assignment(cost)
    return dict(reference=reference,errors=int(cost[i,j].sum()),cpwer=round(100*cost[i,j].sum()/reference,2),speakers=len(b))

def score(ref,doc):
    r=reference_rows(ref);h=hypothesis_rows(doc);n=len(r)
    return dict(reference=n,edits=edits(tokens(" ".join(w[2] for w in ref)),tokens(" ".join(s["text"] for s in doc["segments"]))),
                overlapWords=sum(overlapping(r)),speaker=matched_score(doc,ref),**{"cp":cpwer(ref,doc)})

def candidate(wav,folder,diarizer):
    exe=ROOT/"engine121/streaming/target/release/threadmark-streaming-lab.exe"
    start=time.monotonic()
    with wave.open(str(wav),"rb") as f:
        assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,16000,2)
        audio=np.frombuffer(f.readframes(f.getnframes()),dtype="<i2").astype("<f4")/32768
    length=len(audio)/16000
    with tempfile.TemporaryDirectory() as t:
        pcm=Path(t)/"input.pcm";dest=Path(t)/"output.json";pcm.write_bytes(audio.tobytes())
        p=subprocess.run([exe,folder,diarizer,pcm,dest],stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,timeout=900)
        if p.returncode:raise RuntimeError("streaming runtime failed: "+str(p.returncode)+" "+p.stderr.decode("utf8","replace")[-600:])
        out=json.loads(dest.read_text())
    rows=out["words"];assert rows
    # Native model word times, not manufactured segment subdivisions. Preserve
    # all words including ones slightly past the input boundary due to padding.
    assert all(0<=w["start"]<=w["end"]<=length+5 for w in rows)
    segments=[dict(start=w["start"],end=w["end"],speaker=f"Speaker {w['speaker']+1}",text=w["text"],
                   words=[dict(start=w["start"],end=w["end"],text=w["text"])]) for w in rows]
    elapsed=time.monotonic()-start
    return dict(segments=segments,evidence={}),dict(seconds=round(elapsed,3),speed=round(length/elapsed,3),modelLoadSeconds=out["modelLoadSeconds"],nativeSeconds=out["seconds"])

def main():
    # Filenames expected by crate; original bytes independently checked.
    folder=APP/"models/streaming-lab"
    assets("smcleod/multitalker-parakeet-streaming-0.6b-v1-onnx-int8","6db4ce52ce242d3b5740af3274acbc0aedb0cb20",
           {"encoder.int8.onnx":"encoder.onnx","decoder_joint.int8.onnx":"decoder_joint.onnx","tokenizer.model":"tokenizer.model","multitalker_config.json":"multitalker_config.json"},folder)
    diar=assets("altunenes/parakeet-rs","c0b45070b59cbd8f7a17ed623c6c51486a899d1c",
        {"nemotron-3-diarization/nemotron3_diar_v3.onnx":"diarizer.onnx"},folder)
    ready();case=os.environ["QA_CASE"]
    if case=="ami":
        tasks=[("AMI-"+n,lambda n=n:prepare(n,DIR,"balanced")) for n in ("ES2004a","ES2011a","ES2009a")]
    else:
        tasks=[("MapTask-"+c[0],lambda c=c:maptask.prepare(c,DIR,folder/"fixtures")) for c in maptask.DEV]
    failures=0
    for name,prep in tasks:
        try:
            ref=prep()
            doc,base=run("12.0",loc="meeting",lang="en",n=0,model="rapid",flags=("--detail","efficient"))
            before=score(ref,doc)
            out,perf=candidate(DIR/"meeting.wav",folder,diar["nemotron-3-diarization/nemotron3_diar_v3.onnx"])
            after=score(ref,out)
            print("STREAM121",json.dumps(dict(case=name,baseline=base,baselineScore=before,candidate=perf,candidateScore=after,
            candidateWER=100*after["edits"]/after["reference"],scope="isolated streaming INT8 model native word times; not production queue")),flush=True)
        except Exception as e:
            failures+=1;print("STREAM121_FAILURE",name,type(e).__name__,str(e)[:300],flush=True)
    if failures:raise SystemExit(f"{failures} sample failure(s)")
if __name__=="__main__":main()
