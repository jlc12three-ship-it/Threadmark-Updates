"""Speech-island adaptive recognition experiment.

Use real quiet pauses only; never cut voiced PCM to gain time. Compare to
fixed/overlapping recognition with the same model, machine and recording.
"""
from pathlib import Path
import sys,os,json,time,wave
from bisect import bisect_left,bisect_right
import numpy as np
ROOT=Path(__file__).resolve().parent;APP=Path.cwd()
sys.path[:0]=[str(ROOT),str(APP/'engine'),str(APP),str(ROOT.parent/'prior/speech')]
from rapid_qa import ready
from fixtures import DIR,test_set
from measure import tokens,edits
from rapid_backend import RapidModel
from transcription_overlap import rapid_plan,join_windows
from audit_speech import detect_speech,pad_speech,speech_gaps
RATE=16000

def quiet_midpoints(audio,live):
    accepted=[]
    for (_,b),(c,_) in zip(live,live[1:]):
        if c-b<.55:continue
        mid=(b+c)/2
        snippet=audio[round((mid-.15)*RATE):round((mid+.15)*RATE)]
        if len(snippet) and np.max(np.abs(snippet))<=.018 and np.sqrt(np.mean(snippet**2))<=.003:
            accepted.append(round(mid,3))
    return accepted

def islands(audio,live,lang):
    end=len(audio)/RATE;start=0.;gaps=quiet_midpoints(audio,live)
    target={'en':12.,'pt':12.,'sk':10.}.get(lang,12.)
    width={'en':20.,'pt':24.,'sk':18.}.get(lang,20.)
    while start<end:
        stop=min(end,start+width)
        if stop>=end:
            yield start,stop,True;break
        candidates=gaps[bisect_left(gaps,start+4.5):bisect_right(gaps,stop-.1)]
        if candidates:
            # Prefer a real quiet cut near the desired utterance length.
            point=min(candidates,key=lambda x:abs(x-start-target))
            yield start,point,True;start=point
        else:
            yield start,stop,False;start=stop-3.

def read(model,x,plan,live,lang,experimental):
    rows=[];pending=[];previous=None;safe_cuts=0
    for a,b,safe in plan:
        activity=[(max(a,u),min(b,v)) for u,v in live if u<b and v>a]
        if activity:
            clip=x[round(a*RATE):round(b*RATE)]
            result,_=model.transcribe(clip,language=lang,word_timestamps=True)
            words=[dict(text=w.word,start=w.start,end=w.end,probability=w.probability) for s in result for w in s.words]
            if safe:
                words=model.check_gap(clip,0,len(clip)/RATE,words,[(u-a,v-a) for u,v in activity],'')
                words=model._shift(words,a)
            else:
                words=model.check_gap(x,a,b,model._shift(words,a),live,'')
        else:words=[]
        if previous is None:pending=words
        elif a>=previous-.001:
            rows.extend(pending);pending=words;safe_cuts+=1
        else:
            left,pending,_=join_windows(pending,words,a,previous,live);rows.extend(left)
        previous=b
    rows.extend(pending)
    return rows,safe_cuts

def trial(locale,lang,seconds,skip):
    test_set(locale,seconds,skip=skip)
    with wave.open(str(DIR/(locale+'.wav')),'rb') as f:
        x=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype('f4')/32768.
    ref=tokens((DIR/(locale+'.txt')).read_text(encoding='utf8'))
    live=detect_speech(x,padding=0);speech=pad_speech(live,len(x)/RATE)
    os.environ['THREADMARK_LANGUAGE']=lang
    m=RapidModel(APP/'models/rapid',4)
    for exp in (False,True):
        start=time.monotonic();fallback=m.fallback_windows;native=m.native_windows
        if exp:plan=list(islands(x,live,lang))
        else:plan=[(a,b,b>=len(x)/RATE) for a,b,_ in rapid_plan(0,len(x)/RATE,speech,live)]
        words,cuts=read(m,x,plan,live,lang,exp)
        elapsed=time.monotonic()-start
        # Insert spacing explicitly: each independent native utterance can
        # start without a leading space. Preserve normal lexical boundaries.
        out=tokens(' '.join(w['text'].strip() for w in words))
        print('RAPID_ISLAND',json.dumps(dict(locale=locale,experimental=exp,seconds=round(elapsed,2),
            audio=round(len(x)/RATE,2),speed=round(len(x)/RATE/elapsed,2),wer=round(100*edits(ref,out)/len(ref),2),
            cuts=cuts,windows=len(plan),native=m.native_windows-native,fallback=m.fallback_windows-fallback,
            gaps=len(speech_gaps(words,live)))),flush=True)
if __name__=='__main__':
    ready()
    lang=os.getenv('QA_CASE','en')
    locale={'en':'en_us','pt':'pt_br','sk':'sk_sk'}[lang]
    trial(locale,lang,180,48)
    trial(locale,lang,120,74)
