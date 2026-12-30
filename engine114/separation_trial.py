"""Measure isolated-source recovery on synthetic overlaps of real public speech.

Google FLEURS, Conneau et al. 2022, CC BY 4.0. Audio remains in memory
on the test runner; log numeric metrics only. Use male/female reference
metadata to ensure different sources in each controlled mixture.
"""
from pathlib import Path
import os,sys,io,json,tarfile,time,urllib.request,subprocess
import numpy as np
root=Path(__file__).resolve().parent
APP=Path.cwd()
sys.path[:0]=[str(APP/'engine'),str(APP),str(root.parent/'prior/speech')]
from fixtures import URL,FF
from overlap_review import separate_many,tracks,ReviewError
from source_consistency import consistent,padded_view,fit
from audit_speech import detect_speech
from model_cache import installed
RATE=16000

def pair(locale,skip=8):
    with urllib.request.urlopen(URL+locale+'/dev.tsv',timeout=80) as response:
        rows={r[1]:r for line in response if len(r:=line.decode('utf8').strip().split('\t'))==7}
    selected={};letters=set();count=0
    with urllib.request.urlopen(URL+locale+'/audio/dev.tar.gz',timeout=80) as response:
        with tarfile.open(fileobj=response,mode='r|gz') as archive:
            for member in archive:
                row=rows.get(member.name.rsplit('/',1)[-1])
                if not member.isfile() or not row or row[0] in letters or not 0<member.size<3000000:continue
                letters.add(row[0]);count+=1
                if count<=skip or row[-1] in selected:continue
                raw=subprocess.check_output([str(FF),'-nostdin','-v','error','-protocol_whitelist','pipe','-f','wav','-i','pipe:0','-map','0:a:0','-ar','16000','-ac','1','-f','f32le','-'],input=archive.extractfile(member).read(),timeout=20)
                x=np.frombuffer(raw,dtype='<f4')
                if not 4*RATE<=len(x) or not np.isfinite(x).all() or np.std(x)<.001:continue
                # Preserve original ordering, choose a sustained five-second
                # region by real detector activity, not by recognition.
                spans=detect_speech(x,padding=0)
                if not spans or sum(b-a for a,b in spans)<3:continue
                start=max(0,round((spans[0][0]-.1)*RATE))
                x=x[start:start+5*RATE]
                if len(x)<3.8*RATE:continue
                selected[row[-1]]=x.copy()
                if len(selected)>=2:break
    assert len(selected)==2
    return list(selected.values())

def mix(voices,ratio,offset,short=False):
    isolated=np.zeros((2,8*RATE),dtype='f4')
    for i,(voice,at,gain) in enumerate(zip(voices,(.5,.5+offset),(.045,.045*ratio))):
        if short and i==1:voice=voice[:round(1.25*RATE)]
        length=min(len(voice),len(isolated[i])-round(at*RATE))
        isolated[i,round(at*RATE):round(at*RATE)+length]=voice[:length]*gain/max(1e-8,np.std(voice))
    isolated*=min(1.,.8/np.max(np.abs(isolated.sum(0))))
    return isolated.sum(0),isolated

def sdr(ref,estimate):
    x=ref.astype('f8');y=estimate.astype('f8')
    x-=x.mean();y-=y.mean()
    projection=x*float(x@y)/max(float(x@x),1e-12)
    return 10*np.log10(max(float(projection@projection),1e-12)/max(float((projection-y)@(projection-y)),1e-12))

def quality(ref,estimate):
    scores=np.array([[sdr(x,y) for y in estimate] for x in ref])
    diagonal=[scores[0,0],scores[1,1]]
    crossed=[scores[0,1],scores[1,0]]
    return max((diagonal,crossed),key=sum)

def acceptance(mixture,outputs,variant):
    os.environ['THREADMARK_SEPARATION_VARIANT']=variant
    try:
        signals,spans=tracks(mixture,outputs)
        return True,signals
    except ReviewError:
        return False,outputs

if __name__=='__main__':
    folder=installed(APP/'models','separator')
    assert folder==APP/'models/separator',folder
    for locale in ['en_us','it_it','sk_sk','es_419']:
        voices=pair(locale)
        for ratio,offset,short in [(1.,.9,False),(.40,1.5,True)]:
            mixture,reference=mix(voices,ratio,offset,short)
            extra,left=padded_view(mixture)
            begun=time.monotonic()
            first,second=separate_many([mixture,extra])
            candidate,used=consistent(mixture,first,second[:,left:left+len(mixture)])
            old,b=acceptance(mixture,first,'')
            new,c=acceptance(mixture,candidate,'consistency')
            before=quality(reference,b);after=quality(reference,c)
            raw=quality(reference,np.stack([mixture,mixture]))
            print('OVERLAP',json.dumps(dict(locale=locale,ratio=ratio,short=short,baselineAccepted=old,candidateAccepted=new,
                fused=used,baselineSI=round(float(np.mean(before)),3),candidateSI=round(float(np.mean(after)),3),
                weakestDelta=round(float(min(after)-min(before)),3),candidateGain=round(float(np.mean(after)-np.mean(raw)),3),
                elapsed=round(time.monotonic()-begun,2))),flush=True)
            assert np.isfinite(candidate).all() and candidate.shape==reference.shape
        # A single voice must not be confidently separated into two.
        single=np.pad(voices[0],(8000,max(0,8*RATE-len(voices[0])-8000)))
        extra,left=padded_view(single)
        first,second=separate_many([single,extra])
        candidate,used=consistent(single,first,second[:,left:left+len(single)])
        old,_=acceptance(single,first,'')
        new,_=acceptance(single,candidate,'consistency')
        print('SINGLE',locale,'baseline',old,'candidate',new,'fused',used,flush=True)
