"""Fixed, prespecified AMI windows. No reference-aware clip selection."""
import wave,tempfile
from pathlib import Path
from xml.etree import ElementTree as ET
from meeting_fast import ROOT,fetch,grab,header,tokens
def prepare(meeting,directory,start,length):
    directory.mkdir(parents=True,exist_ok=True)
    end=start+length
    with tempfile.TemporaryDirectory() as t:
        temp=Path(t);words=[]
        for ch in "ABCD":
            dest=temp/(ch+".xml")
            fetch(ROOT+"ami_public_manual_1.6.2/words/"+meeting+"."+ch+".words.xml",dest)
            assert dest.stat().st_size<8_000_000
            for w in ET.fromstring(dest.read_bytes()):
                if w.tag=="w" and w.text and "starttime" in w.attrib:
                    a=float(w.get("starttime"));b=float(w.get("endtime",str(a+.1)))
                    if start<=a<end:words.append((a-start,b-start,w.text,ch))
        words.sort(key=lambda w:w[0])
        assert len(words)>=200 and len({x[3] for x in words})>=2, "fixed clip has too little speech or fewer than two speakers"
        url=ROOT+"amicorpus/"+meeting+"/audio/"+meeting+".Mix-Headset.wav"
        try:
            offset,size=header(grab(url,0,65535));assert 32000*end<=size
            data=grab(url,offset+32000*start,offset+32000*end-1)
        except (OSError,ValueError,AssertionError):
            fetch(url,temp/"m.wav")
            with wave.open(str(temp/"m.wav"),"rb") as src:
                assert src.getframerate()==16000 and src.getnchannels()==1 and src.getsampwidth()==2
                src.setpos(16000*start);data=src.readframes(length*16000)
        assert len(data)==32000*length
        with wave.open(str(directory/"meeting.wav"),"wb") as dst:
            dst.setparams((1,2,16000,0,"NONE","not compressed"));dst.writeframes(data)
        (directory/"meeting.txt").write_text(" ".join(w[2] for w in words),encoding="utf8")
        print("FIXED120",meeting,start,length,"references",len(words),"speakers",len({x[3] for x in words}),flush=True)
    return words
