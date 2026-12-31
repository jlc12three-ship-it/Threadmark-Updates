"""Calibration on development conversations only; no ASR or holdout inference."""
from pathlib import Path
import sys,os,wave,json,tempfile,subprocess,urllib.request,hashlib
from xml.etree import ElementTree as ET
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/p) for p in ("engine122","engine121","engine120","engine118")]
import numpy as np
from meeting_fixed import prepare as ami_prepare
from meeting_fast import ROOT as AMI,fetch
import maptask
from diar_score import measure
from draft_assets import fetch as download
REPO="altunenes/parakeet-rs";REV="c0b45070b59cbd8f7a17ed623c6c51486a899d1c"
NAME="nemotron-3-diarization/nemotron3_diar_v3.onnx"
def model(folder):
    folder.mkdir(parents=True,exist_ok=True)
    with urllib.request.urlopen(f"https://huggingface.co/api/models/{REPO}/revision/{REV}?blobs=true",timeout=60) as r:meta=json.load(r)
    assert meta["sha"]==REV
    item=next(x for x in meta["siblings"] if x["rfilename"]==NAME)
    dest=folder/"diarizer.onnx";expected=item["lfs"]["sha256"];size=item["size"]
    def good(path):
        if not path.exists() or path.stat().st_size!=size:return False
        with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()==expected
    if not good(dest):
        tmp=dest.with_suffix(".partial");download(f"https://huggingface.co/{REPO}/resolve/{REV}/{NAME}",tmp)
        assert good(tmp);tmp.replace(dest)
    print("DIAR122_MODEL",REV,expected,size,flush=True);return dest
def ami_activity(meeting,start,length,temp):
    rows=[];hashes={}
    for ch in "ABCD":
        p=temp/(ch+".segments.xml");fetch(AMI+"ami_public_manual_1.6.2/segments/"+meeting+"."+ch+".segments.xml",p)
        raw=p.read_bytes();hashes[ch]=hashlib.sha256(raw).hexdigest()
        for n in ET.fromstring(raw).iter():
            if n.tag.rsplit("}",1)[-1]!="segment":continue
            # AMI segment annotation uses transcriber_start/transcriber_end in
            # some releases. Missing or malformed time is a fixture failure,
            # never silently remove an unscored human annotation.
            t0=n.get("transcriber_start",n.get("starttime"));t1=n.get("transcriber_end",n.get("endtime"))
            if t0 is None or t1 is None:raise ValueError("untimed human segment; attribute names "+str(sorted(n.attrib)))
            a=float(t0);b=float(t1)
            if b>a and b>start and a<start+length:
                rows.append((max(0.,a-start),min(length,b-start),ch))
    if len({x[2] for x in rows})<2:raise ValueError("AMI speaker segments lack multiple voices")
    print("DIAR122_REFERENCE_ACTIVITY",meeting,hashes,len(rows),flush=True)
    return rows
def native(wav,model_path,temp):
    with wave.open(str(wav),"rb") as f:
        assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,16000,2)
        audio=np.frombuffer(f.readframes(f.getnframes()),dtype="<i2").astype("<f4")/32768
    pcm=temp/"pcm";out=temp/"predictions.json";pcm.write_bytes(audio.tobytes())
    exe=ROOT/"engine122/diar/target/release/threadmark-diar-calibration-lab.exe"
    p=subprocess.run([exe,model_path,pcm,out],stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,timeout=300)
    if p.returncode:raise RuntimeError("native diarizer error "+str(p.returncode)+" "+p.stderr.decode("utf8","replace")[-500:])
    result=json.loads(out.read_text());pcm.unlink();out.unlink();return result,len(audio)/16000

def overlap_expand(base, candidate):
    """Only add quiet voice evidence under another already-confirmed voice.
    Never extend activity into silence; keep exact baseline intervals."""
    out=list(base)
    for a,b,s in candidate:
        for l,r,t in base:
            if s==t:continue
            left=max(a,l);right=min(b,r)
            if right>left:out.append((left,right,s))
    # Coalesce, retaining identity and without creating any gap coverage.
    merged=[]
    for s in sorted({v[2] for v in out}):
        spans=[]
        for a,b,_ in sorted(x for x in out if x[2]==s):
            if spans and a<=spans[-1][1]:spans[-1]=(spans[-1][0],max(spans[-1][1],b))
            else:spans.append((a,b))
        merged.extend((a,b,s) for a,b in spans)
    return merged
def adaptive(native):
    by={v["name"]:[(x["start"],x["end"],x["speaker"]) for x in v["segments"]] for v in native}
    base=by["default"]
    count=len({x[2] for x in base})
    return [
        ("overlap-sensitive",overlap_expand(base,by["extra-sensitive"])),
        ("overlap-pad",overlap_expand(base,by["edge-pad"])),
        ("count-gated-edge",by["edge-pad"] if count>=3 else base),
        ("count-gated-overlap",overlap_expand(base,by["edge-pad"]) if count>=3 else base),
    ]

if __name__=="__main__":
    family=os.environ["QA_CASE"];failed=0
    with tempfile.TemporaryDirectory() as d:
        temp=Path(d);dest=temp/"fixtures";cache=temp/"cache"
        path=model(temp/"models")
        if family=="ami":
            cases=[("ES2004a",780,120),("ES2011a",730,120),("ES2009a",1130,120)]
            if os.environ.get("EXTENDED")=="1":cases=[("ES2002a",600,120),("ES2005a",600,120),("ES2006a",600,120)]
        else:cases=maptask.DEV
        for case in cases:
            try:
                name,start,length=case
                if family=="ami":
                    words=ami_prepare(name,dest,start,length)
                    refs=ami_activity(name,start,length,temp)
                    scope="human AMI timed speaker segments; no forgiveness collar, includes overlap"
                else:
                    words=maptask.prepare(case,dest,cache)
                    refs=[(a,b,s) for a,b,_,s in words]
                    scope="MapTask timed-unit activity proxy; not standard DER"
                raw,duration=native(dest/"meeting.wav",path,temp)
                variants=[]
                for v in raw["variants"]:
                    pred=[(x["start"],x["end"],x["speaker"]) for x in v["segments"]]
                    results=measure(refs,pred,duration,words)
                    variants.append(dict(config={k:val for k,val in v.items() if k!="segments"},score=results))
                for name2,pred in adaptive(raw["variants"]):
                    variants.append(dict(config={"name":name2},score=measure(refs,pred,duration,words)))
                print("DIAR122",json.dumps(dict(case=name,family=family,scope=scope,audioSeconds=duration,
                   modelLoadSeconds=raw["loadSeconds"],diarizationSeconds=raw["inferenceDoneSeconds"],variants=variants)),flush=True)
            except Exception as e:
                failed+=1;print("DIAR122_FAILURE",case,type(e).__name__,str(e)[:400],flush=True)
    if failed:raise SystemExit(f"{failed} samples failed")
