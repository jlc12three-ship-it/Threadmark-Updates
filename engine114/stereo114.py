import sys,array,wave
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'prior/speech'))
from fixtures import DIR,test_set,models
from measure import run
models()
for code,loc in [('it','it_it'),('sk','sk_sk'),('es','es_419'),('de','de_de')]:
    test_set(loc,75,skip=27)
    path=DIR/(loc+'.wav')
    doc,base=run('11.4 mono',loc=loc,lang=code,flags=('--detail','efficient'))
    assert doc['evidence']['language']==code and base['wer']<=25
    with wave.open(str(path),'rb') as f:pcm=array.array('h',f.readframes(f.getnframes()))
    mid=len(pcm)//2
    cut=min(range(mid-4*16000,mid+4*16000,1600),key=lambda x:sum(abs(y) for y in pcm[x-2400:x+2400]))
    lr=array.array('h',[0])*(len(pcm)*2)
    lr[:cut*2:2]=pcm[:cut];lr[cut*2+1::2]=pcm[cut:]
    with wave.open(str(path),'wb') as f:
        f.setparams((2,2,16000,0,'NONE','not compressed'));f.writeframes(lr.tobytes())
    doc,row=run('11.4 stereo',loc=loc,lang=code,n='stereo',flags=('--detail','efficient'))
    assert {s['speaker'] for s in doc['segments']}=={'Speaker 1','Speaker 2'}
    assert doc['evidence']['language']==code and row['wer']<=25
    print('PASS real source language and stereo',code,flush=True)
