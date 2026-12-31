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
from fusion import doc,merge,speaker
from lattice import lattice
from capsule import verify_audio
from scoring import diagnose,reference_rows,hypothesis_rows
from time_consensus import retime

import numpy as np,maptask
from faster_whisper import WhisperModel
import model_cache
def chronological(d):
    words=[]
    for s in d["segments"]:
        for w in s["words"]:
            words.append(dict(start=w["start"],end=w["end"],text=w["text"],speaker=s["speaker"],words=[w]))
    words.sort(key=lambda w:(w["start"],w["speaker"]))
    return dict(segments=words,evidence=d.get("evidence",{}))
def candidate(fmt,ref):
    batch,joint,mode=1,1,"adaptive"
    folder=APP/"models/ultra121";draft=APP/"models"/("ultra-draft-u8" if fmt=="unsigned" else "ultra-draft-lab")
    cond=folder/("ultra-u8" if fmt=="unsigned" else "ultra-int8")
    exe=ROOT/"engine122/reconcile/target/release/threadmark-reconcile-lab.exe"
    start=time.monotonic()
    with wave.open(str(DIR/"meeting.wav"),"rb") as f:
        assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,16000,2)
        audio=np.frombuffer(f.readframes(f.getnframes()),dtype="<i2").astype("<f4")/32768
    length=len(audio)/16000
    with tempfile.TemporaryDirectory() as d:
        pcm=Path(d)/"pcm";out=Path(d)/"out.json";pcm.write_bytes(audio.tobytes())
        p=subprocess.run([exe,draft,cond,folder/"nemotron-3-diarization/nemotron3_diar_v3.onnx",pcm,out,str(batch),str(joint),mode],stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,timeout=900)
        if p.returncode:raise RuntimeError("native runtime failure "+str(p.returncode)+" "+p.stderr.decode("utf8","replace")[-500:])
        raw=json.loads(out.read_text())
    assert tokens(" ".join(w["text"] for w in raw["draft"]))==tokens(raw["draftText"])
    assert tokens(" ".join(w["text"] for w in raw["words"]))==tokens(" ".join(s["text"] for s in raw["utterances"]))
    assert all(0<=w["start"]<=w["end"]<=length+.5 for w in raw["words"]+raw["draft"])
    if not tokens(raw["draftText"]) or not tokens(" ".join(w["text"] for w in raw["words"])):
        raise ValueError("nonempty speech returned empty native lexical stream")
    words=sorted(raw["words"],key=lambda w:(w["start"],w["speaker"]))
    original=doc(words,raw["diarization"])
    corrected,stats=retime(words,raw["draft"],raw["diarization"])
    revised=doc(corrected,raw["diarization"])
    elapsed=time.monotonic()-start
    before,after=score(ref,original),score(ref,revised)
    # Scoring is outside each measured processing interval. Every variant
    # uses the exact same native acoustic observations and speaker turns.
    variants=[]
    turns=raw["diarization"];draft=raw["draft"]
    def evaluate(name,fn):
        tick=time.monotonic();result,meta=fn();extra=time.monotonic()-tick
        outdoc=doc(result,turns);metrics=score(ref,outdoc)
        return dict(variant=name,score=metrics,wer=round(100*metrics["edits"]/metrics["reference"],2),
            seconds=round(elapsed+extra,3),speed=round(length/(elapsed+extra),3),fusionSeconds=round(extra,4),stats=meta,
            editTypes=diagnose(reference_rows(ref),hypothesis_rows(outdoc))["edits"])
    variants.append(evaluate("draft",lambda:([dict(w,speaker=speaker(w,turns)) for w in draft],{})))
    variants.append(evaluate("original-fusion",lambda:merge(draft,corrected,turns)))
    for ex in (False,True):
        def f():
            out,alternatives,info=lattice(draft,corrected,turns,ex)
            return out,info
        variants.append(evaluate("lattice-gap" if ex else "lattice-overlap",f))
    tick=time.monotonic()
    primary,primary_alt,primary_stats=lattice(draft,corrected,turns,False)
    engine=None
    def turbo_read(montage):
        nonlocal engine
        if engine is None:
            engine=WhisperModel(str(APP/"models/turbo"),device="cpu",compute_type="int8",cpu_threads=2,num_workers=1)
        segments,_=engine.transcribe(montage,language="en",beam_size=3,
            word_timestamps=True,vad_filter=False,condition_on_previous_text=False,temperature=0.0)
        out=[]
        for s in segments:
            for w in s.words or []:
                out.append(dict(start=float(w.start),end=float(w.end),text=w.word.strip(),probability=float(w.probability)))
        return out
    capsule,alt,detail=verify_audio(audio,primary,draft,corrected,turns,turbo_read,.15)
    extra=time.monotonic()-tick
    result=score(ref,doc(capsule,turns))
    capsule_result=dict(score=result,wer=round(100*result["edits"]/result["reference"],2),
        seconds=round(elapsed+extra,3),speed=round(length/(elapsed+extra),3),verificationSeconds=round(extra,3),stats=detail,
        retainedAlternatives=len(alt)+len(primary_alt),editTypes=diagnose(reference_rows(ref),hypothesis_rows(doc(capsule,turns)))["edits"])
    assert before["cp"]["errors"]==after["cp"]["errors"],"timing repair changed speaker-stream lexical order"
    return dict(format=fmt,batch=batch,jointThreads=joint,mode=mode,prefillsDoneSeconds=raw["prefillsDoneSeconds"],detectedSpeakers=raw["detectedSpeakers"],adaptiveApplied=raw["adaptiveApplied"],seconds=round(elapsed,3),speed=round(length/elapsed,3),
        draftSeconds=raw["draftSeconds"],diarizationDoneSeconds=raw["diarizationDoneSeconds"],nativeSeconds=raw["nativeSeconds"],
        original=before,retimed=after,originalWER=round(100*before["edits"]/before["reference"],2),retimedWER=round(100*after["edits"]/after["reference"],2),
        nativeDigest=hashlib.sha256(json.dumps(words,sort_keys=True).encode()).hexdigest()[:20],timing=stats,variants=variants,capsule=capsule_result,draftWords=len(raw["draft"]),draftFailure="empty native draft" if not raw["draft"] else None)
ready()
model_cache.prepare(APP/"models","turbo",1,lambda *a:None)
if os.environ["QA_CASE"]=="ami":
    cases=[("AMI-"+n,lambda n=n,s=s:prepare(n,DIR,s,120)) for n,s in (("ES2004a",780),("ES2011a",730),("ES2009a",1130))]
else:
    cases=[("MapTask-"+c[0],lambda c=c:maptask.prepare(c,DIR,APP/"models"/"fixture-lab")) for c in maptask.DEV]
for i,(name,prep) in enumerate(cases):
    ref=prep();baseline,base=run("12.0",loc="meeting",lang="en",n=0,model="rapid",flags=("--detail","efficient"))
    trials=[]
    order=(os.environ["TM_INT_FORMAT"],)
    for fmt in order:
        try:trials.append(candidate(fmt,ref))
        except Exception as e:trials.append(dict(format=fmt,error=str(e)[:500]))
    print("CAPSULE122",json.dumps(dict(case=name,baseline=base,baselineScore=score(ref,chronological(baseline)),trials=trials,
       scope="cold native draft+diarization+full conditioned+time consensus, no desktop queue")),flush=True)
