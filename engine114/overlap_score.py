"""Evaluate detected overlap time against public word-level meeting timing.

This is an overlap-event frame score, not a full diarisation error rate.
No reference speech or transcript text is emitted or included in the release.
"""
import os,sys,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent;APP=Path.cwd()
sys.path[:0]=[str(ROOT),str(APP/'engine'),str(APP),str(ROOT.parent/'prior/speech')]
from rapid_qa import ready
from fixtures import DIR
from measure import run
from meeting_fixture import prepare
from meeting_compare import matched_score

def score(doc,ref):
    dt=.05;n=round(doc['duration']/dt)
    channels={c:np.zeros(n,dtype=bool) for _,_,_,c in ref}
    for a,b,_,c in ref:
        channels[c][max(0,round(a/dt)):min(n,max(round(a/dt)+1,round(b/dt)))]=True
    # Separate reference speaker annotations can overlap. Do not count
    # duplicate words from a single speaker as a concurrent voice.
    truth=sum(channels.values())>=2
    predicted=np.zeros(n,dtype=bool)
    for a,b in doc['evidence'].get('overlaps',[]):
        predicted[max(0,round(a/dt)):min(n,round(b/dt))]=True
    tp=int((truth&predicted).sum());fp=int((~truth&predicted).sum());fn=int((truth&~predicted).sum())
    return dict(reference=round(float(truth.sum())*dt,2),predicted=round(float(predicted.sum())*dt,2),
        precision=round(tp/max(1,tp+fp),3),recall=round(tp/max(1,tp+fn),3),f1=round(2*tp/max(1,2*tp+fp+fn),3))
ready()
meeting=os.getenv('QA_CASE','ES2007a')
ref=prepare(meeting,DIR,'balanced')
for model in ('turbo','rapid'):
    doc,row=run('overlap event screen',loc='meeting',model=model,flags=('--detail','efficient'))
    print('OVERLAP_SCORE',json.dumps(dict(meeting=meeting,model=model,overlap=score(doc,ref),
        speakers=matched_score(doc,ref),wer=row['wer'],speed=row['speed'])),flush=True)
