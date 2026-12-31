"""Paired cold risk-driven hybrid and anonymous speaker sequence assignment.
No human reference enters the inference, verification or speaker path.
"""
from pathlib import Path
import sys,os,json,time,wave,tempfile,subprocess,hashlib
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/p) for p in ("engine123","engine122","engine121","engine120","engine119","engine118","engine114","prior/speech")]+[str(APP/"engine"),str(APP)]
from fixtures import DIR
from measure import run,tokens
from meeting_fixed import prepare
from rapid_qa import ready
from streaming_trial import score
from fusion import doc,speaker
from lattice import lattice
from speaker_path import assign
from scoring import diagnose,reference_rows,hypothesis_rows
import numpy as np,maptask
def chronological(d):
    words=[]
    for s in d["segments"]:
        for w in s["words"]:words.append(dict(start=w["start"],end=w["end"],text=w["text"],speaker=s["speaker"],words=[w]))
    words.sort(key=lambda w:(w["start"],w["speaker"]))
    return dict(segments=words,evidence=d.get("evidence",{}))
def candidate(fmt,budget,ref,planner):
    folder=APP/"models/ultra121";draft=APP/"models"/("ultra-draft-u8" if fmt=="unsigned" else "ultra-draft-lab")
    cond=folder/("ultra-u8" if fmt=="unsigned" else "ultra-int8")
    exe=ROOT/"engine123/hybrid/target/release/threadmark-hybrid-risk-lab.exe";start=time.monotonic()
    with wave.open(str(DIR/"meeting.wav"),"rb") as f:
        assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,16000,2)
        audio=np.frombuffer(f.readframes(f.getnframes()),dtype="<i2").astype("<f4")/32768
    length=len(audio)/16000
    with tempfile.TemporaryDirectory() as d:
        pcm=Path(d)/"pcm";out=Path(d)/"out.json";pcm.write_bytes(audio.tobytes())
        p=subprocess.run([exe,draft,cond,folder/"nemotron-3-diarization/nemotron3_diar_v3.onnx",pcm,out,str(budget),planner],
            stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,timeout=900)
        if p.returncode:raise RuntimeError("native runtime "+str(p.returncode)+" "+p.stderr.decode("utf8","replace")[-450:])
        raw=json.loads(out.read_text())
    assert raw["decodeSeconds"]<=length*budget+.001
    assert tokens(" ".join(w["text"] for w in raw["draft"]))==tokens(raw["draftText"])
    assert tokens(raw["draftText"])
    assert all(0<=w["start"]<=w["end"]<=length+.5 for w in raw["draft"]+raw["conditioned"])
    turns=raw["diarization"];draft=raw["draft"];cond=raw["conditioned"]
    original=[dict(w,speaker=speaker(w,turns)) for w in draft]
    t0=time.monotonic()
    if any(tokens(w["text"]) for w in cond):
        fused,alternatives,stats=lattice(draft,cond,turns,False)
    else:
        fused=original;alternatives=[];stats={}
    fused_time=time.monotonic()-t0
    t0=time.monotonic();final,assignstats=assign(fused,turns,cond);assign_time=time.monotonic()-t0
    elapsed=time.monotonic()-start
    # Evaluation happens strictly after processing timer.
    results={}
    for label,words in (("draft",original),("lattice",fused),("speakerPath",final)):
        d=doc(words,turns);s=score(ref,d);results[label]=dict(score=s,wer=round(100*s["edits"]/s["reference"],2),
             edits=diagnose(reference_rows(ref),hypothesis_rows(d))["edits"])
    return dict(format=fmt,budget=budget,planner=planner,seconds=round(elapsed,3),speed=round(length/elapsed,3),
        decodeSeconds=raw["decodeSeconds"],detectedSpeakers=raw["detectedSpeakers"],
        draftSeconds=raw["draftSeconds"],diarizationDoneSeconds=raw["diarizationDoneSeconds"],prefillSeconds=raw["prefillSeconds"],
        nativeSeconds=raw["seconds"],fusionSeconds=round(fused_time,3),speakerPathSeconds=round(assign_time,3),
        uncertainWords=raw["uncertainWords"],uncoveredTurns=raw["uncoveredTurns"],conditionedWords=len(cond),
        verificationFailure=bool(raw["decodeSeconds"]>0 and not any(tokens(w["text"]) for w in cond)),
        lattice=stats,speakerPath=assignstats,variants=results)
ready()
if os.environ["QA_CASE"]=="ami":
    cases=[("AMI-"+n,lambda n=n,s=s:prepare(n,DIR,s,120)) for n,s in (("ES2004a",780),("ES2011a",730),("ES2009a",1130))]
else:cases=[("MapTask-"+c[0],lambda c=c:maptask.prepare(c,DIR,APP/"models"/"fixture-lab")) for c in maptask.DEV]
for i,(name,prep) in enumerate(cases):
    ref=prep();baseline,base=run("12.0",loc="meeting",lang="en",n=0,model="rapid",flags=("--detail","efficient"))
    trials=[]
    for planner in (("original","coverage") if i%2==0 else ("coverage","original")):
        for budget in (.20,.35):
            try:trials.append(candidate(os.environ["TM_INT_FORMAT"],budget,ref,planner))
            except Exception as e:trials.append(dict(budget=budget,planner=planner,error=str(e)[:500]))
    print("COVERAGE123",json.dumps(dict(case=name,baseline=base,baselineScore=score(ref,chronological(baseline)),
        trials=trials,scope="cold paired coverage-vs-original planner, both same native draft and conditioned model; no desktop queue")),flush=True)
