"""Independent local recovery from mixed and separated audio; never ship output."""
from pathlib import Path
import sys,os,json,time,wave
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/'engine120'),str(ROOT/'engine119'),str(ROOT/'engine118'),str(ROOT/'engine114'),str(ROOT/'prior/speech'),str(APP/'engine'),str(APP)]
import numpy as np
from fixtures import DIR
from rapid_qa import ready
from measure import run,edits
from meeting_fast import prepare as meeting
from rapid_backend import RapidModel,AlignmentError
from model_cache import prepare as models
from zipformer import prepare,load,readings
from scoring import tokens,reference_rows,hypothesis_rows,diagnose
from lexical_recovery import propose,windows
from overlap_review import separate_many,tracks,voice_hints,joint_frames,ReviewError
from audit_speech import detect_speech
from speech_language import configure
case=os.environ["QA_CASE"]
name={"easy":"ES2004a","hard":"ES2011a","fresh":"ES2009a"}[case]
ref=meeting(name,DIR,"balanced");ready()
doc,base=run("11.9",loc="meeting",lang="en",n=0,model="rapid",flags=("--detail","efficient"))
with wave.open(str(DIR/"meeting.wav"),"rb") as f:
    audio=np.frombuffer(f.readframes(f.getnframes()),dtype="<i2").astype("f4")/32768
cache=APP/"models";folder=prepare(cache)
paths=models(cache,"rapid",0,lambda *_:None);models(cache,"separator",1,lambda *_:None)
configure("en","rapid")
started=time.monotonic()
rapid=RapidModel(paths["rapid"],2);zipper=load(folder)
observed=[w for s in doc["segments"] for w in s["words"]]
regions=doc["evidence"].get("overlaps",[])
# Scan ordinary uncovered speech as well as overlap; never infer from silence.
activity=doc["evidence"].get("speech",[])
def gaps():
    for a,b in activity:
        cursor=a
        for w in sorted(observed,key=lambda q:q["start"]):
            if w["end"]<=cursor:continue
            if w["start"]>=b:break
            if w["start"]-cursor>=.32:yield (cursor,min(b,w["start"]))
            cursor=max(cursor,w["end"])
        if b-cursor>=.32:yield cursor,b
ordinary=[];mixed_attempts=0
for a,b,x,y in windows(list(gaps()),len(audio)/16000):
    snippet=audio[round(x*16000):round(y*16000)]
    try:
        mixed_attempts+=1
        ordinary+=propose(rapid._read(snippet),readings(zipper,snippet),observed+ordinary,detect_speech(snippet,padding=0),(a,b),x)
    except (AlignmentError,ValueError,RuntimeError):continue
mixed_seconds=time.monotonic()-started
chosen=windows(regions,len(audio)/16000)
separated=[];valid=0;failure=None
if chosen:
    snippets=[audio[round(x*16000):round(y*16000)] for a,b,x,y in chosen]
    try:outs=separate_many(snippets)
    except ReviewError as e:outs=[];failure=type(e).__name__
    for (a,b,x,y),snippet,out in zip(chosen,snippets,outs):
        try:
            sources,spans=tracks(snippet,out)
            voice_hints(dict(cache=cache,language="en"),sources,spans)
            if joint_frames(sources,spans,(a-x,b-x),relative=.03)<5:continue
            valid+=1
            for source,live in zip(sources,spans):
                separated+=propose(rapid._read(source),readings(zipper,source),observed+ordinary+separated,live,(a,b),x,allow_overlap=True)
        except (ReviewError,AlignmentError,ValueError,RuntimeError):continue
seconds=time.monotonic()-started
# References are accessed only in the scoring section below.
r=reference_rows(ref);h=hypothesis_rows(doc)
def score(words):
    hyp=sorted(h+[(t,w["start"],w["end"],"Unclear") for w in words for t in tokens(w["text"])],key=lambda q:q[1])
    return diagnose(r,hyp)
print("LEXICAL120",json.dumps(dict(case=case,base=base,rawBefore=diagnose(r,h),timeSortedBefore=score([]),ordinaryAfter=score(ordinary),combinedAfter=score(ordinary+separated),
    ordinaryWords=len(ordinary),separatedWords=len(separated),mixAttempts=mixed_attempts,overlapAttempts=len(chosen),validSeparated=valid,separatorFailure=failure,
    mixedSeconds=round(mixed_seconds,3),extraSeconds=round(seconds,3),endToEndSpeed=round(120/(base["seconds"]+seconds),3))),flush=True)
