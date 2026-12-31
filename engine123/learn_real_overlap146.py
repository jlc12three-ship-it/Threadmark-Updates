"""Repair training-only data selection and download preflight. Same six public
AMI groups as 14.5; no development/qualification group may be selected.
All windows are selected from annotation activity BEFORE audio/model scoring.
No transcripts/voice data published. Original mixed mono is verified against
synchronized channels, no artificial replacement if transport fails.
"""
import os,sys,time,tempfile,wave,json,gzip,base64,hashlib,urllib.request,concurrent.futures
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
import learn_real_overlap145 as m
from meeting_fast import ROOT,header,grab,fetch

LABELS=list('ABCD'); DT=.02

def intervals(ref):
    end=max(b for a,b,_,_ in ref);ts=np.arange(int(np.ceil(end/DT))+1)*DT
    diff=np.zeros((4,len(ts)+1),np.int32)
    for a,b,_,who in ref:
        if who not in LABELS or b<=a:continue
        l=max(0,int(np.ceil((a-.045)/DT))); r=min(len(ts),int(np.floor((b+.045)/DT))+1)
        if r>l:diff[LABELS.index(who),l]+=1;diff[LABELS.index(who),r]-=1
    return np.cumsum(diff[:,:-1],axis=1)>0

def choose(ref,length=120):
    # No recognized words, model outputs, isolated-channel metrics or folds
    # enter this procedure. Require a sufficient sample of each speaker's
    # exclusive activity as well as simultaneous speech for training.
    act=intervals(ref);count=act.sum(axis=0);solo=act&(count==1);co=act&(count>=2)
    def prefix(x):return np.concatenate([np.zeros((len(x),1),np.int32),np.cumsum(x,axis=1)],axis=1)
    s=prefix(solo);c=prefix(co);n=int(length/DT);out=[]
    for start in range(60,int((act.shape[1]-n)*DT),15):
        a=int(start/DT);b=a+n;ex=(s[:,b]-s[:,a])*DT;over=(c[:,b]-c[:,a])*DT
        if min(ex)<3.0 or min(over)<.75 or sum(over)<10.:continue
        score=min(ex)*2+min(over)*3+min(60.,sum(over))*.08
        out.append((score,start,ex.tolist(),over.tolist()))
    if not out:raise ValueError('no training-only annotation window with all four voices')
    return max(out,key=lambda x:(x[0],-x[1]))

def read_refs(name,folder):
    out=[]
    for ch in LABELS:
        p=folder/f'{ch}.xml';fetch(ROOT+'ami_public_manual_1.6.2/words/'+name+'.'+ch+'.words.xml',p)
        assert p.stat().st_size<8_000_000
        for w in ET.fromstring(p.read_bytes()):
            if w.tag=='w' and w.text and 'starttime' in w.attrib:
                a=float(w.get('starttime'));b=float(w.get('endtime',str(a+.1)))
                if 0<=a<b:out.append((a,b,'',ch))
    if not out:raise ValueError('no training activity annotation')
    return sorted(out)

def audio_slice(name,kind,start,length,folder):
    part=name+'/audio/'+name+'.'+kind+'.wav';urls=[m.SOURCE+part,ROOT+'amicorpus/'+part]
    # Original training mix and each headset are exact PCM frames. Prefer
    # bounded byte ranges, use alternate host, and only then full download.
    errs=[];total=32000*length
    for delay in (0,2,5):
        time.sleep(delay)
        for j,url in enumerate(urls):
            try:
                offset,size=header(grab(url,0,65535));assert 32000*(start+length)<=size
                b=grab(url,offset+32000*start,offset+32000*(start+length)-1)
                if len(b)!=total:raise ValueError('PCM range incomplete')
                return np.frombuffer(b,dtype='<i2').astype(np.float32)/32768
            except (OSError,ValueError,AssertionError) as ex:errs.append((j,type(ex).__name__,str(ex)[:80]))
    for url in urls:
        p=folder/(kind+'.wav')
        try:
            with urllib.request.urlopen(url,timeout=65) as r,p.open('wb') as f:
                remain=180_000_000
                while True:
                    b=r.read(min(1<<20,remain+1))
                    if not b:break
                    remain-=len(b)
                    if remain<0:raise ValueError('PCM download exceeded 180 MB bound')
                    f.write(b)
            with wave.open(str(p),'rb') as f:
                assert (f.getnchannels(),f.getsampwidth(),f.getframerate())==(1,2,m.SR)
                f.setpos(start*m.SR);b=f.readframes(length*m.SR)
            if len(b)!=total:raise ValueError('full PCM slice incomplete')
            return np.frombuffer(b,dtype='<i2').astype(np.float32)/32768
        except (OSError,ValueError,AssertionError,wave.Error) as ex:errs.append(('full',type(ex).__name__,str(ex)[:80]))
        finally:p.unlink(missing_ok=True)
    raise ValueError('all source transports failed for '+kind+': '+str(errs[-5:]))

def load(case):
    name,_,length=case
    with tempfile.TemporaryDirectory() as d:
        folder=Path(d);all_ref=read_refs(name,folder);score,start,ex,co=choose(all_ref,length)
        print('REAL146_WINDOW',json.dumps(dict(case=name,start=start,length=length,exclusiveSeconds=ex,overlapSeconds=co)),flush=True)
        ref=[(max(a-start,0.),min(b-start,length),'',who) for a,b,_,who in all_ref if b>start and a<start+length]
        kinds=['Mix-Headset']+[f'Headset-{i}' for i in range(4)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            signals=list(pool.map(lambda kind:audio_slice(name,kind,start,length,folder),kinds))
    mix=signals[0];heads,labels,identity=m.align_channels(np.stack(signals[1:]),ref);gain,verified=m.verify_mix(mix,heads)
    print('REAL146_PREFLIGHT',json.dumps(dict(case=name,start=start,**identity,**verified)),flush=True)
    if not verified['verified']:raise ValueError('original mixture not verified')
    return (name,mix,heads*gain[:,None],ref,labels),start

def test():
    # Build four non-overlapping activity blocks interspersed with naturalistic
    # simultaneous intervals for the deterministic annotation-window selector.
    rows=[]
    for i in range(4):
        for j in range(12):
            t=60+10*j+i*1.7;rows.append((t,t+1.5,'',LABELS[i]));rows.append((t+7.5,t+9,'',LABELS[i]))
    rows.append((240,241,'','A'));s,t,ex,co=choose(rows,120)
    assert min(ex)>=3. and min(co)>=.75 and t>=60
    print('REAL146_TESTS_PASS',flush=True)

if __name__=='__main__':
    test()
    if '--test' in sys.argv:raise SystemExit(0)
    ts=[];vs=[];details=[];failures=[];windows={};began=time.monotonic()
    for role,cases in [('train',m.TRAIN),('validation',m.VALID)]:
        for case in cases:
            try:
                clip,start=load(case);windows[case[0]]=start;rows,d=m.prepare_features(clip,role=='train')
                (ts if role=='train' else vs).extend(rows)
                if role=='validation':details.append(d)
            except Exception as e:
                failures.append((role,case[0]));print('REAL146_FAILURE',role,case[0],type(e).__name__,str(e)[:500],flush=True)
    if len(m.TRAIN)-sum(k=='train' for k,c in failures)<3 or len(m.VALID)-sum(k=='validation' for k,c in failures)<2:
        raise SystemExit('insufficient verified original mixture training / validation groups')
    model,metrics=m.fit(ts,vs);scores=[]
    for d in details:scores.extend(m.evaluate(model,d))
    gain=float(np.mean([x['gainDb'] for x in scores])) if scores else -99.
    accepted=bool(len(scores)>=6 and gain>=.50 and sum(x['gainDb']>0 for x in scores)>=.65*len(scores))
    print('REAL146_SUMMARY',json.dumps(dict(accepted=accepted,meanGainDb=gain,voices=len(scores),failures=failures,windows=windows,seconds=time.monotonic()-began,**metrics)),flush=True)
    if accepted:
        payload=dict(schema=1,attribution=m.ATTRIBUTION,training=[c[0] for c in m.TRAIN if c[0] in windows],validation=[c[0] for c in m.VALID if c[0] in windows],windows=windows,parameters={k:v.tolist() for k,v in model.items()},metrics=metrics)
        enc=gzip.compress(json.dumps(payload,separators=(',',':'),allow_nan=False).encode(),mtime=0)
        print('REAL146_MODEL',hashlib.sha256(enc).hexdigest(),base64.b64encode(enc).decode(),flush=True)
