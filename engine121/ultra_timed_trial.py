"""Native word chronology and matched speaker attribution of quantized Ultra.
No reference information used to choose inference config. Default .5s skip is
diagnostic only; evaluate a low 80ms minimum to avoid dropping short replies.
"""
from pathlib import Path
import sys,os,json,time,wave,tempfile,subprocess
from collections import Counter
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/p) for p in ("engine121","engine120","engine119","engine118","engine114","prior/speech")]+[str(APP/"engine"),str(APP)]
from fixtures import DIR
from measure import run,edits,tokens
from meeting_fast import prepare
from rapid_qa import ready
from scoring import reference_rows,hypothesis_rows,overlapping
from error_events import edit_events
from streaming_trial import score
import maptask
import numpy as np
def chronological(doc):
    words=[]
    for s in doc["segments"]:
        if tokens(" ".join(w["text"] for w in s["words"]))!=tokens(s["text"]):
            raise ValueError("native words disagree with utterance text")
        for w in s["words"]:
            words.append(dict(start=w["start"],end=w["end"],text=w["text"],speaker=s["speaker"],words=[w]))
    words.sort(key=lambda w:(w["start"],w["speaker"]))
    return dict(segments=words,evidence=doc.get("evidence",{}))
def scored(ref,doc):
    result=score(ref,doc)
    r=reference_rows(ref);h=hypothesis_rows(doc)
    result["rawWER"]=round(100*result["edits"]/result["reference"],2)
    result["editTypes"]=dict(Counter(t for t,_ in edit_events(r,h)))
    return result
folder=APP/"models"/"ultra121";exe=ROOT/"engine121/ultra_timed/target/release/threadmark-ultra-timed-lab.exe"
def candidate(chunk,minimum):
    start=time.monotonic()
    with wave.open(str(DIR/"meeting.wav"),"rb") as f:
        assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,16000,2)
        audio=np.frombuffer(f.readframes(f.getnframes()),dtype="<i2").astype("<f4")/32768
    length=len(audio)/16000
    with tempfile.TemporaryDirectory() as d:
        inp=Path(d)/"input.pcm";out=Path(d)/"output.json";inp.write_bytes(audio.tobytes())
        p=subprocess.run([exe,folder/"ultra-int8",folder/"nemotron-3-diarization/nemotron3_diar_v3.onnx",inp,out,str(chunk),str(minimum)],
                         stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,timeout=900)
        if p.returncode:raise RuntimeError("engine exit "+str(p.returncode)+" "+p.stderr.decode("utf8","replace")[-400:])
        data=json.loads(out.read_text())
    segs=data["segments"];assert segs
    for s in segs:
        s["speaker"]=f"Speaker {s['speaker']+1}"
        assert all(0<=w["start"]<=w["end"]<=length+.5 for w in s["words"])
    doc=chronological(dict(segments=segs,evidence={}))
    sec=time.monotonic()-start
    return doc,dict(chunk=chunk,minSpeech=minimum,seconds=round(sec,3),speed=round(length/sec,3),nativeSeconds=data["seconds"],modelLoadSeconds=data["modelLoadSeconds"])
ready()
if os.environ["QA_CASE"]=="ami":
    cases=[("AMI-"+n,lambda n=n:prepare(n,DIR,"balanced")) for n in ("ES2004a","ES2011a","ES2009a")]
else:
    cases=[("MapTask-"+c[0],lambda c=c:maptask.prepare(c,DIR,APP/"models"/"fixture-lab")) for c in maptask.DEV]
for name,prep in cases:
    ref=prep()
    doc,base=run("12.0",loc="meeting",lang="en",n=0,model="rapid",flags=("--detail","efficient"))
    baseline=scored(ref,chronological(doc))
    results=[]
    for chunk,minimum in ((20,.5),(20,.08),(12,.08),(30,.08)):
        try:
            out,perf=candidate(chunk,minimum)
            results.append(dict(perf=perf,score=scored(ref,out)))
        except Exception as e:results.append(dict(chunk=chunk,minSpeech=minimum,failure=str(e)[:500]))
    print("TIMED121",json.dumps(dict(case=name,baseline=base,baselineChronological=baseline,trials=results,
         scope="native word timestamps and anonymous speakers; includes PCM and model startup, excludes application queue")),flush=True)
