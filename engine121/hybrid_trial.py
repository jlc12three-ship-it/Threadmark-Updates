"""Paired released 12.0 versus compact primary + bounded conditioned overlap.
Native time and speaker attribution, all original draft words conserved.
"""
from pathlib import Path
import sys,os,json,time,wave,tempfile,subprocess
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/p) for p in ("engine121","engine120","engine119","engine118","engine114","prior/speech")]+[str(APP/"engine"),str(APP)]
from fixtures import DIR
from measure import run,tokens
from meeting_fast import prepare
from rapid_qa import ready
from scoring import reference_rows,hypothesis_rows,overlapping
from streaming_trial import score
from fusion import merge,doc,speaker
import numpy as np
import maptask
def candidate(budget,onset,ref):
    exe=ROOT/"engine121/hybrid/target/release/threadmark-hybrid-lab.exe"
    folder=APP/"models"/"ultra121";draft=APP/"models"/"ultra-draft-lab"
    start=time.monotonic()
    with wave.open(str(DIR/"meeting.wav"),"rb") as f:
        assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,16000,2)
        audio=np.frombuffer(f.readframes(f.getnframes()),dtype="<i2").astype("<f4")/32768
    length=len(audio)/16000
    with tempfile.TemporaryDirectory() as d:
        pcm=Path(d)/"input.pcm";out=Path(d)/"output.json";pcm.write_bytes(audio.tobytes())
        p=subprocess.run([exe,draft,folder/"ultra-int8",folder/"nemotron-3-diarization/nemotron3_diar_v3.onnx",pcm,out,str(budget),str(onset)],
                         stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,timeout=900)
        if p.returncode:raise RuntimeError("hybrid engine error "+str(p.returncode)+" "+p.stderr.decode("utf8","replace")[-450:])
        data=json.loads(out.read_text())
    assert tokens(" ".join(w["text"] for w in data["draft"]))==tokens(data["draftText"])
    assert all(0<=w["start"]<=w["end"]<=length+.5 for w in data["draft"]+data["conditioned"])
    assert data["decodeSeconds"]<=length*budget+1e-4
    original=[dict(w,speaker=speaker(w,data["diarization"])) for w in data["draft"]]
    merged,stats=merge(data["draft"],data["conditioned"],data["diarization"])
    outdoc=doc(merged,data["diarization"]);draftdoc=doc(original,data["diarization"])
    elapsed=time.monotonic()-start
    base=score(ref,draftdoc);hybrid=score(ref,outdoc)
    return dict(budget=budget,onset=onset,seconds=round(elapsed,3),speed=round(length/elapsed,3),draftScore=base,hybridScore=hybrid,
                draftWER=round(100*base["edits"]/base["reference"],2),hybridWER=round(100*hybrid["edits"]/hybrid["reference"],2),
                decodeSeconds=data["decodeSeconds"],draftSeconds=data["firstPassSeconds"],diarizationDoneSeconds=data["diarizationDoneSeconds"],fusion=stats)
ready()
if os.environ["QA_CASE"]=="ami":
    cases=[("AMI-"+n,lambda n=n:prepare(n,DIR,"balanced")) for n in ("ES2004a","ES2011a","ES2009a")]
else:
    cases=[("MapTask-"+c[0],lambda c=c:maptask.prepare(c,DIR,APP/"models"/"fixture-lab")) for c in maptask.DEV]
for name,prep in cases:
    ref=prep()
    baseline,base=run("12.0",loc="meeting",lang="en",n=0,model="rapid",flags=("--detail","efficient"))
    trials=[]
    for budget,onset in ((.15,.5),(.30,.5),(.30,.4)):
        try:trials.append(candidate(budget,onset,ref))
        except Exception as e:trials.append(dict(budget=budget,onset=onset,error=str(e)[:500]))
    print("HYBRID121",json.dumps(dict(case=name,baseline=base,baselineScore=score(ref,baseline),trials=trials,
         scope="isolated PCM decode, draft, diarization, bounded verification and word-conserving fusion; no production queue")),flush=True)
