"""Calibration screen for fast-first, selective Turbo fallback.

Independent FLEURS dev utterances; report counts and scores only.  The
reference is used exclusively for evaluation.  No learned user voice bank.
"""
from pathlib import Path
import sys,os,json,time,tarfile,urllib.request,subprocess
import numpy as np
ROOT=Path(__file__).resolve().parent;APP=Path.cwd()
sys.path[:0]=[str(ROOT),str(APP/'engine'),str(APP),str(ROOT.parent/'prior/speech')]
from rapid_qa import ready
from fixtures import URL,FF
from measure import tokens,edits
from rapid_backend import RapidModel
from faster_whisper import WhisperModel

def utterances(locale,skip,n):
    prefix=URL+locale+'/'
    with urllib.request.urlopen(prefix+'dev.tsv',timeout=100) as response:
        rows={r[1]:r for line in response if len(r:=line.decode('utf8').strip().split('\t'))==7}
    seen=set()
    with urllib.request.urlopen(prefix+'audio/dev.tar.gz',timeout=90) as response:
        with tarfile.open(fileobj=response,mode='r|gz') as z:
            count=0
            for m in z:
                row=rows.get(m.name.rsplit('/',1)[-1])
                if not row or row[0] in seen or not m.isfile() or not 0<m.size<3000000:continue
                seen.add(row[0])
                if len(seen)<=skip:continue
                pcm=subprocess.check_output([FF,'-nostdin','-v','error','-protocol_whitelist','pipe','-f','wav','-i','pipe:0','-map','0:a:0','-ar','16000','-ac','1','-f','f32le','-'],input=z.extractfile(m).read(),timeout=20)
                ref=tokens(row[3])
                audio=np.frombuffer(pcm,dtype='<f4')
                if len(ref)<5 or not 2<=len(audio)/16000<=18:continue
                yield audio,ref
                count+=1
                if count>=n:break
    assert count==n

def features(words,x):
    if not words:return 1.,1.,1.,1.
    prob=np.array([w['probability'] for w in words])
    # Cross-model calibrated estimates cannot use raw TDT confidence as a
    # universal probability. Compare candidate risk order, not percentages.
    return (1-float(np.mean(prob)),1-float(np.quantile(prob,.1)),
            float(np.mean(prob<.65)),float(np.mean(prob<.45)))

def test(locale,lang):
    ready()
    fast=RapidModel(APP/'models/rapid',4)
    slow=WhisperModel(str(APP/'models/turbo'),device='cpu',compute_type='int8',cpu_threads=4,local_files_only=True)
    fast.fallback=slow;fast.checked_fallback=True
    records=[]
    for x,ref in utterances(locale,skip=60,n=32):
        a=time.monotonic()
        segments,_=fast.transcribe(x,language=lang,word_timestamps=True)
        rows=[dict(text=w.word,start=w.start,end=w.end,probability=w.probability) for s in segments for w in s.words]
        fasttime=time.monotonic()-a
        a=time.monotonic()
        ss,_=slow.transcribe(x,language=lang,beam_size=3,word_timestamps=True,temperature=0.,condition_on_previous_text=False)
        slower=tokens(' '.join(s.text for s in ss))
        slowtime=time.monotonic()-a
        quicker=tokens(' '.join(w['text'] for w in rows))
        records.append(dict(n=len(ref),fast=edits(ref,quicker),slow=edits(ref,slower),features=features(rows,x),ft=fasttime,st=slowtime,secs=len(x)/16000))
    train=records[:16];test=records[16:]
    def score(rows,rule=None):
        n=sum(r['n'] for r in rows);d=0.;wall=sum(r['ft'] for r in rows);fallback=0
        for r in rows:
            use=rule is not None and rule(r)
            d+=r['slow'] if use else r['fast']
            if use:wall+=r['st'];fallback+=1
        return dict(wer=round(100*d/n,2),speed=round(sum(r['secs'] for r in rows)/wall,2),fallback=fallback,utterances=len(rows))
    result=dict(locale=locale,fast=score(test),turbo=dict(wer=round(100*sum(r['slow'] for r in test)/sum(r['n'] for r in test),2),
        speed=round(sum(r['secs'] for r in test)/sum(r['st'] for r in test),2)))
    # Choose only a one-dimensional calibration threshold. No held-out
    # references are involved in threshold or feature selection.
    base=score(train)
    candidates=[]
    for i in range(4):
        for q in (.60,.75,.85):
            threshold=float(np.quantile([r['features'][i] for r in train],q))
            sc=score(train,lambda r:r['features'][i]>threshold)
            if sc['wer']<base['wer']-.3 and sc['speed']>1.5 and sc['fallback']<=8:
                candidates.append((sc['wer']+.3*sc['fallback'],i,threshold,sc))
    if candidates:
        _,i,threshold,train_score=min(candidates,key=lambda row:row[0])
        result.update(feature=i,threshold=round(threshold,4),calibration=train_score,heldout=score(test,lambda r:r['features'][i]>threshold))
    else:result['heldout']=None
    print('RAPID_ROUTER',json.dumps(result),flush=True)
if __name__=='__main__':
    lang=os.getenv('QA_CASE','en')
    test({'en':'en_us','it':'it_it','sk':'sk_sk','es':'es_419'}[lang],lang)
