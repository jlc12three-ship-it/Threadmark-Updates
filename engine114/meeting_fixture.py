"""CC BY 4.0 AMI Meeting Corpus evaluation (Carletta et al. 2005).
https://groups.inf.ed.ac.uk/ami/ . Test audio is held temporarily only.
Reference timing selects clips before any recognition or clustering.
"""
import os,sys,time,tempfile,shutil,wave,urllib.request
from pathlib import Path
import xml.etree.ElementTree as ET
import re
ROOT="https://huggingface.co/datasets/ggfox00000/dia-AMICorpus-all/resolve/a249db53de253a3a0a864c93a51d613159dfec7c/"

def tokens(text):return re.findall(r"[^\W_]+",text.casefold())

def fetch(url,dest):
    for delay in (0,5,10):
        time.sleep(delay)
        try:
            with urllib.request.urlopen(url,timeout=85) as response,dest.open('wb') as out:
                assert response.geturl().startswith('https://')
                shutil.copyfileobj(response,out)
            return
        except OSError:
            if delay==10:raise

def prepare(meeting,directory,kind="balanced"):
    directory.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        fetch(ROOT+"amicorpus/"+meeting+"/audio/"+meeting+".Mix-Headset.wav",tmp/'m.wav')
        words=[]
        for channel in "ABCD":
            dest=tmp/(channel+'.xml')
            fetch(ROOT+"ami_public_manual_1.6.2/words/"+meeting+"."+channel+".words.xml",dest)
            assert dest.stat().st_size<8000000
            for w in ET.fromstring(dest.read_bytes()):
                if w.tag!='w' or not w.text or 'starttime' not in w.attrib:continue
                start=float(w.get('starttime'))
                end=float(w.get('endtime',str(start+.1)))
                words.append((start,end,w.text,channel))
        words.sort(key=lambda w:w[0])
        length=120
        def counts(t0):
            return sorted(sum(len(tokens(w)) for t,e,w,ch in words if t0<=t<t0+length and ch==c) for c in "ABCD")
        starts=list(range(240,int(words[-1][0])-length,10))
        assert starts
        if kind=="balanced":
            start=max(starts,key=counts)
        else:
            # Independent time range with a strongly dominant voice, useful
            # for evaluating false identity splits.
            start=max(starts,key=lambda t:counts(t)[-1]/max(1,sum(counts(t))))
        end=start+length
        words=[(a-start,b-start,w,ch) for a,b,w,ch in words if start<=a<end]
        with wave.open(str(tmp/'m.wav'),'rb') as src:
            assert src.getframerate()==16000 and src.getnchannels()==1 and src.getsampwidth()==2
            src.setpos(16000*start)
            data=src.readframes(length*16000)
            assert len(data)==32000*length
        with wave.open(str(directory/'meeting.wav'),'wb') as dst:
            dst.setparams((1,2,16000,0,'NONE','not compressed'));dst.writeframes(data)
        (directory/'meeting.txt').write_text(' '.join(w[2] for w in words),encoding='utf8')
        print('REFERENCE',meeting,kind,start,end,'speaker tokens',
              sorted(sum(len(tokens(w)) for _,_,w,ch in words if ch==c) for c in "ABCD"),flush=True)
        return words
