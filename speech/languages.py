"""Additional held-out speech, portable captions, independent stereo channel check."""
import array,wave,os,shutil,sys
from measure import run,APP,DIR
from fixtures import test_set,models
models()
for code in ("it","sk"):
    loc=code+"_"+code
    fixture=DIR/(loc+'.wav')
    # Skip the first five clips used during development.
    test_set(loc,85,skip=5)
    doc,score=run('holdout',loc=loc,lang=code,flags=('--detail','efficient'))
    assert doc['evidence']['language']==code
    assert score['wer']<=22 and score['words']>=.90*score['reference']
    with wave.open(str(fixture),'rb') as src:
        pcm=array.array('h',src.readframes(src.getnframes()))
    mid=len(pcm)//2
    cut=min(range(mid-6*16000,mid+6*16000,1600),
            key=lambda x:sum(abs(y) for y in pcm[x-2400:x+2400]))
    lr=array.array('h',[0])*(len(pcm)*2)
    lr[:cut*2:2]=pcm[:cut]
    lr[cut*2+1::2]=pcm[cut:]
    with wave.open(str(fixture),'wb') as out:
        out.setparams((2,2,16000,0,'NONE','not compressed'))
        out.writeframes(lr.tobytes())
    stereo,stats=run('separate channels',loc=loc,lang=code,n='stereo',flags=('--detail','efficient'))
    labels={s['speaker'] for s in stereo['segments']}
    assert labels=={'Speaker 1','Speaker 2'}
    assert stereo['evidence']['language']==code and stats['wer']<=25
    print('PASS held-out source language and independent stereo labels',code,flush=True)