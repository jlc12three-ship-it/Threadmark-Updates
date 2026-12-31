"""Exact AMI reference-selected excerpt, range transport with full-download fallback.
Evaluation only. No audio is written to release artifacts or logs.
"""
import sys,struct,urllib.request,re,time,tempfile,wave,shutil
from pathlib import Path
from xml.etree import ElementTree as ET
ROOT="https://huggingface.co/datasets/ggfox00000/dia-AMICorpus-all/resolve/a249db53de253a3a0a864c93a51d613159dfec7c/"
def tokens(text): return re.findall(r"[^\W_]+",text.casefold())
def fetch(url,dest):
    for delay in (0,3,8):
        time.sleep(delay)
        try:
            with urllib.request.urlopen(url,timeout=65) as r,dest.open('wb') as f:shutil.copyfileobj(r,f)
            return
        except OSError:
            if delay==8:raise
def grab(url,a,b):
    req=urllib.request.Request(url,headers={'Range':f'bytes={a}-{b}','Accept-Encoding':'identity'})
    with urllib.request.urlopen(req,timeout=65) as r:
        if r.status!=206 or not (r.headers.get('Content-Range') or '').startswith(f'bytes {a}-{b}/'):
            raise ValueError('HTTP range unsupported')
        value=r.read(b-a+2)
        if len(value)!=b-a+1:raise ValueError('HTTP range incomplete')
        return value
def header(raw):
    if raw[:4]!=b'RIFF' or raw[8:12]!=b'WAVE':raise ValueError('Not a PCM RIFF file')
    offset=12;fmt=None
    while offset+8<=len(raw):
        name,size=struct.unpack_from('<4sI',raw,offset);offset+=8
        if name==b'data':
            if fmt!=(1,1,16000,32000,2,16):raise ValueError('Unexpected PCM format')
            return offset,size
        if offset+size>len(raw):raise ValueError('WAV header too long')
        if name==b'fmt ' and size>=16:fmt=struct.unpack_from('<HHIIHH',raw,offset)
        offset+=size+(size%2)
    raise ValueError('No PCM data')
def prepare(meeting,directory,kind='balanced'):
    directory.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        tmp=Path(td);words=[]
        for ch in 'ABCD':
            dest=tmp/(ch+'.xml')
            fetch(ROOT+'ami_public_manual_1.6.2/words/'+meeting+'.'+ch+'.words.xml',dest)
            assert dest.stat().st_size<8000000
            for w in ET.fromstring(dest.read_bytes()):
                if w.tag=='w' and w.text and 'starttime' in w.attrib:
                    t=float(w.get('starttime'));e=float(w.get('endtime',str(t+.1)))
                    words.append((t,e,w.text,ch))
        words.sort(key=lambda w:w[0]);length=120
        def counts(t0):return sorted(sum(len(tokens(w)) for t,e,w,ch in words if t0<=t<t0+length and ch==c) for c in 'ABCD')
        starts=list(range(240,int(words[-1][0])-length,10));assert starts
        start=max(starts,key=counts) if kind=='balanced' else max(starts,key=lambda t:counts(t)[-1]/max(1,sum(counts(t))))
        end=start+length
        url=ROOT+'amicorpus/'+meeting+'/audio/'+meeting+'.Mix-Headset.wav'
        try:
            offset,size=header(grab(url,0,65535))
            assert 32000*end<=size
            data=grab(url,offset+32000*start,offset+32000*end-1)
            transport='range'
        except (OSError,ValueError,AssertionError):
            fetch(url,tmp/'m.wav')
            with wave.open(str(tmp/'m.wav'),'rb') as src:
                assert src.getframerate()==16000 and src.getnchannels()==1 and src.getsampwidth()==2
                src.setpos(16000*start);data=src.readframes(length*16000)
            transport='full'
        assert len(data)==32000*length
        with wave.open(str(directory/'meeting.wav'),'wb') as dst:
            dst.setparams((1,2,16000,0,'NONE','not compressed'));dst.writeframes(data)
        words=[(a-start,b-start,w,ch) for a,b,w,ch in words if start<=a<end]
        (directory/'meeting.txt').write_text(' '.join(w[2] for w in words),encoding='utf8')
        print('REFERENCE118',meeting,kind,start,end,'transport',transport,'bytes',len(data),flush=True)
        return words
