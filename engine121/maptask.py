"""Map Task: official stereo conversation, equal-gain mono fold-down.
No ground truth or speaker count reaches the recognizer. All fixed windows are
chosen before any candidate predictions; reserve quadrants 5-8 for qualification.
"""
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile
from math import gcd,isfinite
import wave,hashlib,tempfile
from collections import Counter
import numpy as np
from scipy.signal import resample_poly
from specialist import fetch
from scoring import tokens,overlapping,reference_rows
ROOT="https://groups.inf.ed.ac.uk/maptask/"
# q1ec1 was rejected before inference: too little second-speaker speech.
# Fixed alternative development IDs, not drawn from held-out quadrants.
DEV=(("q2nc1",30,120),("q3ec4",30,120),("q4nc4",30,120))
# Qualification IDs will be locked only after the public file index and durations
# are validated. Do not use these unused quadrants for development.
RESERVED_QUADS=(5,6,7,8)

def parse(raw,channel):
    rows=[];stats=Counter()
    for node in ET.fromstring(raw).iter():
        if node.tag.rsplit("}",1)[-1]!="tu":continue
        stats["units"]+=1
        t=node.get("start");e=node.get("end")
        text=" ".join("".join(node.itertext()).split())
        if not tokens(text):
            stats["empty_or_nonlexical"]+=1;continue
        if t is None or e is None:
            # We cannot place an untimed lexical unit. Fail rather than drop it.
            raise ValueError("untimed lexical annotation")
        start,end=float(t),float(e)
        if not (isfinite(start) and isfinite(end) and 0<=start<=end):
            raise ValueError("invalid annotation time")
        if len(tokens(text))>1:stats["multiword_units"]+=1
        rows.append((start,end,text,channel))
    return rows,dict(stats)

def prepare(case,directory,cache):
    name,start,length=case;end=start+length
    cache.mkdir(parents=True,exist_ok=True);directory.mkdir(parents=True,exist_ok=True)
    archive=cache/"hcrcmaptask.nxtformatv2-2.zip"
    if not archive.exists():fetch(ROOT+archive.name,archive)
    with ZipFile(archive) as z:
        words=[];details={}
        for ch in ("g","f"):
            matches=[p for p in z.namelist() if p.rsplit("/",1)[-1]==f"{name}.{ch}.timed-units.xml"]
            if len(matches)!=1:raise ValueError(f"missing/ambiguous timed unit annotation {name}/{ch}; examples {[p for p in z.namelist() if name in p][:12]}")
            rows,stats=parse(z.read(matches[0]),ch);words+=rows;details[ch]=stats
    words=sorted([(a-start,min(b,end)-start,t,ch) for a,b,t,ch in words if start<=a<end],key=lambda w:w[0])
    counts=Counter(ch for a,b,t,ch in words for _ in tokens(t))
    if len(counts)!=2 or min(counts.values())<20:raise ValueError("fixture has insufficient two-speaker speech")
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/"stereo.wav"
        fetch(ROOT+"signals/dialogues/"+name+".mix.wav",path)
        with wave.open(str(path),"rb") as f:
            rate=f.getframerate();channels=f.getnchannels()
            if channels!=2 or f.getsampwidth()!=2 or f.getnframes()<rate*end:
                raise ValueError(f"unexpected audio: {rate} Hz {channels} channels {f.getsampwidth()} bytes")
            f.setpos(rate*start);data=f.readframes(rate*length)
        audio=np.frombuffer(data,dtype="<i2").astype(np.float64).reshape(-1,2).mean(axis=1)
        g=gcd(rate,16000);audio=resample_poly(audio,16000//g,rate//g)
        audio=np.clip(np.rint(audio),-32768,32767).astype("<i2")
        assert len(audio)==16000*length
    with wave.open(str(directory/"meeting.wav"),"wb") as f:
        f.setparams((1,2,16000,0,"NONE","not compressed"));f.writeframes(audio.tobytes())
    (directory/"meeting.txt").write_text(" ".join(w[2] for w in words),encoding="utf8")
    rr=reference_rows(words)
    print("MAPTASK_REFERENCE",name,start,length,"rate",rate,"counts",dict(counts),"overlapWords",sum(overlapping(rr)),
          "archiveSHA",hashlib.sha256(archive.read_bytes()).hexdigest(),"audioSHA",hashlib.sha256(audio.tobytes()).hexdigest(),"annotations",details,flush=True)
    return words

if __name__=="__main__":
    x=b'<root><tu start="0.2" end="0.5">so</tu><tu start="0.8" end="1.2">you know</tu><sil start="1.2" end="1.5"/></root>'
    rows,stats=parse(x,"g")
    assert rows==[(.2,.5,"so","g"),(.8,1.2,"you know","g")] and stats["multiword_units"]==1
    try:parse(b'<root><tu>hello</tu></root>',"g")
    except ValueError:pass
    else:raise AssertionError("missing times silently dropped")
    print("PASS timed unit handling")
