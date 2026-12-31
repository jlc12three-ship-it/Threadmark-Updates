"""Development-only comparison: cold model runtime, native batch and joint
thread tuning, independent observed-word time consensus."""
from pathlib import Path
import sys,os,json,time,wave,tempfile,subprocess,hashlib
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/p) for p in ("engine122","engine121","engine120","engine119","engine118","engine114","prior/speech")]+[str(APP/"engine"),str(APP)]
from fixtures import DIR
from measure import run,tokens
from meeting_fixed import prepare
from rapid_qa import ready
from streaming_trial import score
from fusion import doc
from time_consensus import retime
from verify_consensus import verify
import zipformer
import numpy as np,maptask
def chronological(d):
    words=[]
    for s in d["segments"]:
        for w in s["words"]:
            words.append(dict(start=w["start"],end=w["end"],text=w["text"],speaker=s["speaker"],words=[w]))
    words.sort(key=lambda w:(w["start"],w["speaker"]))
    return dict(segments=words,evidence=d.get("evidence",{}))
def candidate(batch,joint,mode,ref):
    folder=APP/"models/ultra121";draft=APP/"models/ultra-draft-lab"
    exe=ROOT/"engine122/reconcile/target/release/threadmark-reconcile-lab.exe"
    start=time.monotonic()
    with wave.open(str(DIR/"meeting.wav"),"rb") as f:
        assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,16000,2)
        audio=np.frombuffer(f.readframes(f.getnframes()),dtype="<i2").astype("<f4")/32768
    length=len(audio)/16000
    with tempfile.TemporaryDirectory() as d:
        pcm=Path(d)/"pcm";out=Path(d)/"out.json";pcm.write_bytes(audio.tobytes())
        p=subprocess.run([exe,draft,folder/"ultra-int8",folder/"nemotron-3-diarization/nemotron3_diar_v3.onnx",pcm,out,str(batch),str(joint),mode],stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,timeout=900)
        if p.returncode:raise RuntimeError("native runtime failure "+str(p.returncode)+" "+p.stderr.decode("utf8","replace")[-500:])
        raw=json.loads(out.read_text())
    assert tokens(" ".join(w["text"] for w in raw["draft"]))==tokens(raw["draftText"])
    assert tokens(" ".join(w["text"] for w in raw["words"]))==tokens(" ".join(s["text"] for s in raw["utterances"]))
    assert all(0<=w["start"]<=w["end"]<=length+.5 for w in raw["words"]+raw["draft"])
    if not raw["words"]:raise ValueError("nonempty speech returned empty conditioned transcript")
    words=sorted(raw["words"],key=lambda w:(w["start"],w["speaker"]))
    original=doc(words,raw["diarization"])
    corrected,stats=retime(words,raw["draft"],raw["diarization"])
    revised=doc(corrected,raw["diarization"])
    elapsed=time.monotonic()-start
    before,after=score(ref,original),score(ref,revised)
    vresult=None
    if mode=="adaptive" and raw["draft"]:
        verify_start=time.monotonic();rec=None
        def read(a,b):
            nonlocal rec
            if rec is None:rec=zipformer.load(APP/"models/zipformer-lab",threads=2)
            left=max(0,int(a*16000));right=min(len(audio),int(np.ceil(b*16000)))
            return zipformer.readings(rec,audio[left:right],left/16000)
        out,alternatives,detail=verify(corrected,raw["draft"],raw["diarization"],length,read,.15)
        extra=time.monotonic()-verify_start
        metrics=score(ref,doc(out,raw["diarization"]))
        vresult=dict(stats=detail,alternativesRetained=len(alternatives),score=metrics,
            wer=round(100*metrics["edits"]/metrics["reference"],2),
            seconds=round(elapsed+extra,3),speed=round(length/(elapsed+extra),3),verificationSeconds=round(extra,3))
    assert before["cp"]["errors"]==after["cp"]["errors"],"timing repair changed speaker-stream lexical order"
    return dict(batch=batch,jointThreads=joint,mode=mode,prefillsDoneSeconds=raw["prefillsDoneSeconds"],detectedSpeakers=raw["detectedSpeakers"],adaptiveApplied=raw["adaptiveApplied"],seconds=round(elapsed,3),speed=round(length/elapsed,3),
        draftSeconds=raw["draftSeconds"],diarizationDoneSeconds=raw["diarizationDoneSeconds"],nativeSeconds=raw["nativeSeconds"],
        original=before,retimed=after,originalWER=round(100*before["edits"]/before["reference"],2),retimedWER=round(100*after["edits"]/after["reference"],2),
        nativeDigest=hashlib.sha256(json.dumps(words,sort_keys=True).encode()).hexdigest()[:20],timing=stats,verification=vresult,draftWords=len(raw["draft"]),draftFailure="empty native draft" if not raw["draft"] else None)
ready()
zipformer.prepare(APP/"models")
if os.environ["QA_CASE"]=="ami":
    cases=[("AMI-"+n,lambda n=n,s=s:prepare(n,DIR,s,120)) for n,s in (("ES2004a",780),("ES2011a",730),("ES2009a",1130))]
else:
    cases=[("MapTask-"+c[0],lambda c=c:maptask.prepare(c,DIR,APP/"models"/"fixture-lab")) for c in maptask.DEV]
for i,(name,prep) in enumerate(cases):
    ref=prep();baseline,base=run("12.0",loc="meeting",lang="en",n=0,model="rapid",flags=("--detail","efficient"))
    trials=[]
    order=("serial","parallel","adaptive") if i%2==0 else ("adaptive","parallel","serial")
    for mode in order:
        try:trials.append(candidate(1,1,mode,ref))
        except Exception as e:trials.append(dict(mode=mode,error=str(e)[:500]))
    print("LANE122",json.dumps(dict(case=name,baseline=base,baselineScore=score(ref,chronological(baseline)),trials=trials,
       scope="cold native draft+diarization+full conditioned+time consensus, no desktop queue")),flush=True)
