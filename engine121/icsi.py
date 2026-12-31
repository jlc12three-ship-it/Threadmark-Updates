"""ICSI mixed-headset fixture adapter; pinned NXT corpus mirror (CC BY 4.0).
The corpus has overlapping natural group conversation. No reference labels,
speaker count or text go to ASR. Holdout meeting IDs must never be tuned on.
"""
from pathlib import Path
import json,urllib.request,hashlib,wave,tempfile,re,math
from collections import Counter
from xml.etree import ElementTree as ET
from meeting_fast import fetch,grab,header
from scoring import tokens,reference_rows,overlapping
REPO="ggfox00000/dia-ICSIMeetingCorpus-all"
REV="e0cf8ffbd8d4e6a876378e68bdba0119b382c9c8"
BASE=f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/"
# These three are the Lhotse evaluation subset; never use in development.
HOLDOUT=(("Bmr013",600,180),("Bmr018",600,180),("Bro021",600,180))
# Optional distinct development recordings.
DEV=(("Bmr021",600,120),("Bns001",600,120))
def index(folder,meeting):
    url=f"https://huggingface.co/api/datasets/{REPO}/tree/{REV}/{folder}?limit=1000"
    results=[]
    for _ in range(10):
        with urllib.request.urlopen(url,timeout=60) as r:
            results.extend(json.load(r));link=r.headers.get("Link","")
        match=re.search(r'<([^>]+)>;\s*rel="next"',link)
        if not match:break
        url=match.group(1)
        if not url.startswith(f"https://huggingface.co/api/datasets/{REPO}/"):raise ValueError("unexpected paging link")
    else:raise ValueError("too many pages")
    return sorted(row["path"] for row in results if row.get("type")=="file" and row["path"].rsplit("/",1)[-1].startswith(meeting+"."))
def words_xml(raw,channel,start,end):
    # Preserve all lexical tokens including speech hesitations. Untimed
    # words outside selected interval can be excluded only if both adjacent
    # timed words make their placement unambiguous.
    rawwords=[];stats=Counter()
    for node in ET.fromstring(raw):
        if node.tag.rsplit("}",1)[-1]!="w":continue
        t=" ".join("".join(node.itertext()).split())
        if not tokens(t):stats["nonlexical"]+=1;continue
        try:a=float(node.get("starttime",""));b=float(node.get("endtime",""))
        except ValueError:a=b=None
        if a is not None and not (math.isfinite(a) and math.isfinite(b) and 0<=a<=b):raise ValueError("invalid word clock")
        rawwords.append((a,b,t));stats["lexical"]+=1
    # Precompute nearest next timed onset, and maintain preceding timed end.
    nexts=[float("inf")]*len(rawwords);future=float("inf")
    for i in range(len(rawwords)-1,-1,-1):
        nexts[i]=future
        if rawwords[i][0] is not None:future=rawwords[i][0]
    words=[];past=0.
    for i,(a,b,t) in enumerate(rawwords):
        if a is None:
            stats["untimed"]+=1
            if past<end and nexts[i]>=start:raise ValueError("untimed lexical annotation may fall in window")
            continue
        past=max(past,b)
        if start<=a<end:words.append((a-start,min(b,end)-start,t,channel))
    return words,dict(stats)
def prepare(case,directory):
    name,start,length=case;end=start+length
    directory.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as d:
        tmp=Path(d);paths=index("ICSI/Words",name)
        if len(paths)<3:raise ValueError("too few speaker annotation files")
        words=[];stats={};hashes={}
        for pathname in paths:
            channel=Path(pathname).name.split(".")[1]
            dest=tmp/(channel+".xml");fetch(BASE+pathname,dest)
            raw=dest.read_bytes();hashes[channel]=hashlib.sha256(raw).hexdigest()
            rows,s=words_xml(raw,channel,start,end);words+=rows;stats[channel]=s
        words.sort(key=lambda w:(w[0],w[3]))
        counts=Counter(ch for a,b,w,ch in words for _ in tokens(w))
        if len(counts)<2 or sum(counts.values())<100:raise ValueError("selected window lacks sufficient reference speech")
        url=BASE+f"Signals/{name}/{name}.interaction.wav"
        try:
            offset,size=header(grab(url,0,65535))
            if 32000*end>size:raise ValueError("insufficient length")
            data=grab(url,offset+32000*start,offset+32000*end-1)
            transport="range"
        except (OSError,ValueError,AssertionError):
            fetch(url,tmp/"source.wav")
            with wave.open(str(tmp/"source.wav"),"rb") as f:
                if (f.getnchannels(),f.getframerate(),f.getsampwidth())!=(1,16000,2):
                    raise ValueError(f"unexpected ICSI signal format {f.getparams()}")
                f.setpos(16000*start);data=f.readframes(16000*length)
            transport="full"
        assert len(data)==32000*length
    with wave.open(str(directory/"meeting.wav"),"wb") as f:
        f.setparams((1,2,16000,0,"NONE","not compressed"));f.writeframes(data)
    (directory/"meeting.txt").write_text(" ".join(w[2] for w in words),encoding="utf8")
    print("ICSI_REFERENCE",json.dumps(dict(case=name,start=start,seconds=length,transport=transport,words=dict(counts),
        overlapWords=sum(overlapping(reference_rows(words))),sourceRevision=REV,audioSHA=hashlib.sha256(data).hexdigest(),annotationSHAs=hashes,annotations=stats)),flush=True)
    return words

if __name__=="__main__":
    sample=b'<r><w starttime="1.0" endtime="1.2">um</w><w starttime="2.0" endtime="2.2">yes</w><w>not timed</w><w starttime="5.0" endtime="5.2">okay</w></r>'
    rows,s=words_xml(sample,"A",0,1.5)
    assert rows==[(1.,1.2,"um","A")] and s["untimed"]==1
    try:words_xml(sample,"A",2.5,4.0)
    except ValueError:pass
    else:raise AssertionError("untimed reference silently excluded")
    print("PASS ICSI timed-word, untimed ambiguity and filler handling")
