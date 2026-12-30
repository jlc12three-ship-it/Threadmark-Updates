from pathlib import Path
import sys,os,json,time,wave
from difflib import SequenceMatcher
import numpy as np
ROOT=Path(__file__).resolve().parent;APP=Path.cwd()
sys.path[:0]=[str(APP/'engine'),str(APP),str(ROOT.parent/'prior/speech'),str(ROOT)]
from fixtures import DIR,test_set
from measure import tokens,edits
from model_cache import prepare
from rapid_backend import RapidModel
from audit_speech import detect_speech,pad_speech,speech_gaps
from transcription_overlap import join_windows
def schedule(duration,live,width,adaptive):
    a=0.;previous=None
    while a<duration:
        b=min(duration,a+width)
        if adaptive and b<duration:
            # A verified >=450ms quiet break can replace a fixed cut.
            gaps=[(v+w)/2 for (_,v),(w,_) in zip(live,live[1:]) if w-v>=.45 and b-4<=(v+w)/2<=b+2]
            if gaps:b=min(gaps,key=lambda p:abs(p-b))
        yield a,b
        if b>=duration:break
        # The overlapping context still corroborates a seam. Use less
        # overlap only for short contexts, never without shared speech.
        a=b-(3. if width<25 else 5.)
def decode(model,audio,live,width,lang,adaptive):
    duration=len(audio)/16000;rows=[];pending=[];previous=None;gaps=0
    for a,b in schedule(duration,live,width,adaptive):
        if any(u<b and v>a for u,v in live):
            clip=audio[round(a*16000):round(b*16000)]
            output,_=model.transcribe(clip,language=lang,word_timestamps=True)
            words=[dict(text=w.word,start=round(a+w.start,3),end=round(a+w.end,3),probability=w.probability) for s in output for w in s.words]
            words=model.check_gap(audio,a,b,words,live,'')
        else:words=[]
        if previous is not None:
            left,pending,_=join_windows(pending,words,a,previous,live)
            rows.extend(left)
        else:pending=words
        previous=b
        if b>=duration:rows.extend(pending)
    return rows
def compare(model,loc,lang,seconds,skip):
    test_set(loc,seconds,skip=skip)
    with wave.open(str(DIR/(loc+'.wav')),'rb') as f:x=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype('f4')/32768
    ref=tokens((DIR/(loc+'.txt')).read_text(encoding='utf8'))
    live=detect_speech(x,padding=0)
    for width,adaptive in [(30,False),(20,False),(18,True),(24,True)]:
        before=model.fallback_windows;retries=model.alignment_retries;started=time.monotonic()
        words=decode(model,x,live,width,lang,adaptive)
        elapsed=time.monotonic()-started
        result=tokens(''.join(w['text'] for w in words))
        print('RAPID_WINDOW',json.dumps(dict(locale=loc,width=width,adaptive=adaptive,
            wer=round(100*edits(ref,result)/len(ref),2),speed=round(len(x)/16000/elapsed,2),
            gaps=len(speech_gaps(words,live)),fallback=model.fallback_windows-before,retry=model.alignment_retries-retries)),flush=True)
if __name__=='__main__':
    from rapid_qa import ready
    ready()
    model=RapidModel(APP/'models/rapid',4)
    group=os.getenv('QA_CASE','en')
    for loc,lang,seconds,skip in ([('en_us','en',180,12),('pt_br','pt',85,30)] if group=='en' else [('sk_sk','sk',100,29),('sk_sk','sk',100,43),('de_de','de',100,19)]):
        compare(model,loc,lang,seconds,skip)
