"""Strict AMI reference preflight for untouched evaluation meeting series.
Use native word bounds only; fail ambiguous lexical annotations.
"""
from pathlib import Path
import wave,tempfile,hashlib,json
from collections import Counter
from meeting_fast import ROOT,fetch,grab,header
from icsi import words_xml
from scoring import tokens,reference_rows,overlapping
HOLDOUT=(("ES2014a",600,180),("IS1009a",600,180),("TS3003a",600,180),("TS3007a",600,180))
def prepare(case,directory):
    name,start,length=case;end=start+length
    directory.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as d:
        temp=Path(d);words=[];hashes={};stats={}
        for ch in "ABCD":
            p=temp/(ch+".xml");fetch(ROOT+"ami_public_manual_1.6.2/words/"+name+"."+ch+".words.xml",p)
            raw=p.read_bytes();hashes[ch]=hashlib.sha256(raw).hexdigest()
            rows,s=words_xml(raw,ch,start,end);words+=rows;stats[ch]=s
        words.sort(key=lambda w:(w[0],w[3]))
        counts=Counter(ch for a,b,w,ch in words for _ in tokens(w))
        if sum(counts.values())<200 or len(counts)<2:raise ValueError("insufficient speech")
        url=ROOT+"amicorpus/"+name+"/audio/"+name+".Mix-Headset.wav"
        try:
            offset,size=header(grab(url,0,65535));assert 32000*end<=size
            data=grab(url,offset+32000*start,offset+32000*end-1);transport="range"
        except (OSError,ValueError,AssertionError):
            fetch(url,temp/"source.wav")
            with wave.open(str(temp/"source.wav"),"rb") as f:
                assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,16000,2)
                f.setpos(16000*start);data=f.readframes(16000*length)
            transport="full"
        assert len(data)==32000*length
    with wave.open(str(directory/"meeting.wav"),"wb") as f:
        f.setparams((1,2,16000,0,"NONE","not compressed"));f.writeframes(data)
    (directory/"meeting.txt").write_text(" ".join(w[2] for w in words),encoding="utf8")
    print("AMI121_REFERENCE",json.dumps(dict(case=name,start=start,seconds=length,transport=transport,words=dict(counts),
        overlapWords=sum(overlapping(reference_rows(words))),audioSHA=hashlib.sha256(data).hexdigest(),annotationSHAs=hashes,annotations=stats)),flush=True)
    return words
