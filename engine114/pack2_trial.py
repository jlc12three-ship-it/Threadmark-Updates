"""Measure source-clock speech packing on dense speech and inserted true pauses."""
from pathlib import Path
import sys,os,json,wave
from difflib import SequenceMatcher
import numpy as np
ROOT=Path(__file__).resolve().parent
APP=Path.cwd()
sys.path[:0]=[str(ROOT.parent/'prior/speech'),str(APP/'engine'),str(APP),str(ROOT)]
from fixtures import DIR,test_set,models
from measure import run,tokens
from audit_speech import detect_speech
from silence_pack import build,RATE
from overlay import apply

def read(path):
    with wave.open(str(path),'rb') as f:
        assert f.getframerate()==RATE and f.getnchannels()==1
        return np.frombuffer(f.readframes(f.getnframes()),dtype='<i2')

def write(path,pcm):
    with wave.open(str(path),'wb') as dest:
        dest.setparams((1,2,RATE,0,'NONE','not compressed'))
        dest.writeframes(pcm.astype('<i2',copy=False).tobytes())

def pause_fixture(locale):
    audio=read(DIR/(locale+'.wav'))
    intervals=detect_speech(audio.astype('f4')/32768,padding=0)
    # Select real pauses in separate portions of the source; inserting
    # silence at these points changes no spoken samples or reference words.
    gaps=[(a,b) for (_,a),(b,_) in zip(intervals,intervals[1:]) if b-a>=.32]
    assert len(gaps)>=4,len(gaps)
    cut=[]
    groups=np.array_split(np.arange(len(gaps)),min(12,len(gaps)))
    for group in groups:
        x,y=max((gaps[j] for j in group),key=lambda gap:gap[1]-gap[0])
        a,b=round(x*RATE),round(y*RATE)
        centre=(a+b)//2
        cut.append(centre)
    segments=[];last=0;removed=0;pauses=[]
    for j,point in enumerate(cut):
        n=(4+(j%3))*RATE
        segments.extend((audio[last:point],np.zeros(n,dtype='<i2')))
        start=(point+removed)/RATE
        pauses.append((start,start+n/RATE))
        removed+=n;last=point
    segments.append(audio[last:])
    sparse=np.concatenate(segments)
    new=locale+'_pauses'
    write(DIR/(new+'.wav'),sparse)
    (DIR/(new+'.txt')).write_bytes((DIR/(locale+'.txt')).read_bytes())
    live=detect_speech(sparse.astype('f4')/32768,padding=0)
    p=build(sparse.astype('f4')/32768,live)
    print('PACK_FIXTURE',json.dumps(dict(source=len(audio)/RATE,spaced=len(sparse)/RATE,inserted=removed/RATE,eligible=0 if p is None else p.removed/RATE)),flush=True)
    return new,pauses

def word_times(doc):
    return [(token,w['start'],w['end']) for s in doc['segments'] for w in s['words'] for token in tokens(w['text'])]

def compare(locale,lang,pauses=(),reverse=False):
    values={}
    for variant in (['pack',''] if reverse else ['', 'pack']):
        os.environ['THREADMARK_TURBO_VARIANT']=variant
        doc,row=run(variant or 'released policy',loc=locale,lang=lang,flags=('--detail','efficient'))
        values[variant]=(doc,row)
    a,base=values[''];b,candidate=values['pack']
    one,two=word_times(a),word_times(b)
    matches=SequenceMatcher(None,[w[0] for w in one],[w[0] for w in two],autojunk=False)
    errors=[]
    for i,j,n in matches.get_matching_blocks():
        errors.extend(abs(one[i+k][1]-two[j+k][1]) for k in range(n))
    in_pause=sum(any(a+.35<(t+e)/2<b-.35 for a,b in pauses) for _,t,e in two)
    old_pause=sum(any(a+.35<(t+e)/2<b-.35 for a,b in pauses) for _,t,e in one)
    timing=candidate['timings']
    print('PACK_COMPARISON',json.dumps(dict(locale=locale,baselineWER=base['wer'],candidateWER=candidate['wer'],
        saved=round(100*(1-candidate['seconds']/base['seconds']),2),baselineSpeed=base['speed'],speed=candidate['speed'],
        clamped=timing.get("packClamped",0),packedSeconds=timing['packedSeconds'],fallback=timing['packFallback'],candidateWordsInPause=in_pause,
        baselineWordsInPause=old_pause,matched=len(errors),medianTiming=round(float(np.median(errors)),3),
        p95Timing=round(float(np.quantile(errors,.95)),3))),flush=True)

if __name__=='__main__':
    models()
    test_set('en_us',150,skip=31)
    spaced,pauses=pause_fixture('en_us')
    compare('en_us','en',reverse=True)
    compare(spaced,'en',pauses)
