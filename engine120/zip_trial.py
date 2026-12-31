"""Lexical decode ceiling: not an end-to-end speed claim."""
from pathlib import Path
import sys,os,json,time,math
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/'engine120'),str(ROOT/'engine119'),str(ROOT/'engine118'),str(ROOT/'engine114'),str(ROOT/'prior/speech'),str(APP/'engine'),str(APP)]
from fixtures import DIR
from meeting_fast import prepare as meeting
from measure import tokens,edits
from zipformer import prepare,load,readings
import wave,numpy as np
folder=prepare(APP/"models")
for case,name in [("easy","ES2004a"),("hard","ES2011a"),("fresh","ES2009a")]:
    ref=meeting(name,DIR,"balanced")
    truth=tokens(" ".join(x[2] for x in ref))
    with wave.open(str(DIR/"meeting.wav"),"rb") as wav:
        assert wav.getnchannels()==1 and wav.getframerate()==16000 and wav.getsampwidth()==2
        audio=np.frombuffer(wav.readframes(wav.getnframes()),dtype="<i2").astype("f4")/32768
    for search in ("greedy_search","modified_beam_search"):
        start=time.monotonic();rec=load(folder,search)
        out=[];pending=[];previous=None
        for left in range(0,120,17):
            right=min(120,left+20)
            rows=readings(rec,audio[left*16000:right*16000],left)
            if previous is not None:
                center=(left+previous)/2
                # Token-level onset anchor with deterministic nearest seam.
                anchors=[]
                for i,(a,t) in enumerate(pending):
                    if not left<=t<=previous:continue
                    for j,(b,v) in enumerate(rows):
                        if tokens(a)==tokens(b) and abs(t-v)<=.35:anchors.append((abs(t-center),i,j))
                if anchors:
                    _,i,j=min(anchors);out.extend(pending[:i]);pending=rows[j:]
                else:
                    out.extend(x for x in pending if x[1]<center);pending=[x for x in rows if x[1]>=center]
            else:pending=rows
            previous=right
            if right>=120:break
        out.extend(pending);seconds=time.monotonic()-start
        hypothesis=tokens(" ".join(t for t,_ in out));error=edits(truth,hypothesis)
        print("ZIP120",json.dumps(dict(case=case,search=search,seconds=round(seconds,3),speed=round(120/seconds,3),reference=len(truth),words=len(hypothesis),errors=error,wer=round(100*error/len(truth),2),scope="recognition-only, no speaker analysis")),flush=True)
        del rec
