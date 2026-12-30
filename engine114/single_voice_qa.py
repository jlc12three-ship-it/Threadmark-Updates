"""Check automatic speaker identity against real individual FLEURS reads."""
import os,sys,time,json,wave
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent;APP=Path.cwd()
sys.path[:0]=[str(ROOT),str(APP/'engine'),str(APP),str(ROOT.parent/'prior/speech')]
from rapid_router import utterances
from rapid_qa import ready
from fixtures import DIR
from measure import run
ready()
lang=os.getenv('QA_CASE','en');locale={'en':'en_us','it':'it_it','sk':'sk_sk'}[lang]
for index,(audio,ref) in enumerate(utterances(locale,skip=102,n=4)):
    file=DIR/(locale+'.wav')
    with wave.open(str(file),'wb') as f:
        f.setparams((1,2,16000,0,'NONE','not compressed'))
        f.writeframes(np.rint(np.clip(audio,-1,1)*32767).astype('<i2').tobytes())
    (DIR/(locale+'.txt')).write_text(' '.join(ref),encoding='utf8')
    metrics=[]
    for model in ('turbo','rapid'):
        doc,row=run('individual read',locale,lang,model=model,n=0,flags=('--detail','efficient'))
        labels={s['speaker'] for s in doc['segments'] if s['speaker'].startswith('Speaker ')}
        metrics.append(dict(model=model,labels=len(labels),wer=row['wer'],unassigned=sum(1 for s in doc['segments'] if not s['speaker'].startswith('Speaker ')),count=doc['evidence'].get('speakerCount')))
    print('SINGLE_VOICE',json.dumps(dict(locale=locale,index=index,seconds=round(len(audio)/16000,2),metrics=metrics)),flush=True)
