"""Paired word-level anonymous speaker accuracy on AMI meeting excerpts."""
import os,sys,json,tempfile
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
ROOT=Path(__file__).resolve().parent
APP=Path.cwd()
sys.path[:0]=[str(ROOT.parent/'prior/speech'),str(APP/'engine'),str(APP),str(ROOT)]
from fixtures import DIR,models
from measure import run,tokens
from long_meeting_fixture import prepare
from overlay import apply

def matched_score(doc,words):
    reference=[(token,t,ch) for t,e,w,ch in words for token in tokens(w)]
    hyp=[(token,w['start'],s['speaker']) for s in doc['segments'] for w in s['words'] for token in tokens(w['text'])]
    n,m=len(reference),len(hyp)
    # Longest ordered set of lexical matches within 600ms. Minimise timing
    # error for equally complete alignments. Each reference word votes once.
    lengths=np.zeros((n+1,m+1),dtype=np.int16)
    costs=np.zeros((n+1,m+1),dtype=np.float64)
    trace=np.zeros((n+1,m+1),dtype=np.uint8)
    for i,(token,t,_) in enumerate(reference,1):
        for j,(u,v,_) in enumerate(hyp,1):
            best=(int(lengths[i-1,j]),float(costs[i-1,j]),1)
            left=(int(lengths[i,j-1]),float(costs[i,j-1]),2)
            if (left[0],-left[1])>(best[0],-best[1]):best=left
            if token==u and abs(t-v)<=.6:
                match=(int(lengths[i-1,j-1])+1,float(costs[i-1,j-1])+abs(t-v),3)
                if (match[0],-match[1])>(best[0],-best[1]):best=match
            lengths[i,j],costs[i,j],trace[i,j]=best
    pairs=[];i=n;j=m
    while i and j:
        route=int(trace[i,j])
        if route==3:
            pairs.append((reference[i-1][2],hyp[j-1][2]));i-=1;j-=1
        elif route==1:i-=1
        else:j-=1
    predicted=sorted({p for _,_,p in hyp if p.startswith('Speaker ')})
    actual=sorted({r for _,_,r in reference})
    matrix=np.zeros((len(actual),len(predicted)),dtype=int)
    for a,b in pairs:
        if b in predicted:matrix[actual.index(a),predicted.index(b)]+=1
    if matrix.size:
        rows,cols=linear_sum_assignment(matrix,maximize=True);good=int(matrix[rows,cols].sum())
    else:good=0
    return dict(reference=n,matched=len(pairs),correct=good,
                accuracy=round(100*good/max(1,len(pairs)),2),labels=len(predicted),
                unclear=sum(b not in predicted for a,b in pairs),
                bySpeaker=sorted(int(x) for x in matrix.sum(axis=1)),
                countEvidence=doc['evidence'].get('speakerCount'),dominantEvidence=doc['evidence'].get('dominantVoice'),globalIdentity=doc['evidence'].get('globalIdentity'))

def case(meeting,kind):
    words=prepare(meeting,DIR,kind)
    saved=(APP/'engine/run.py').read_bytes()
    added=[APP/path for path,row in json.loads((ROOT/'speaker-changes.json').read_text()).items() if row['before'] is None]
    assert all(not p.exists() for p in added)
    with tempfile.TemporaryDirectory() as cache:
        doc,row=run('11.3 released',loc='meeting',flags=('--detail','efficient'),cache=cache)
        baseline=matched_score(doc,words)
        print('SPEAKER_BASELINE',json.dumps(dict(meeting=meeting,kind=kind,**baseline,wer=row['wer'])),flush=True)
        try:
            apply(APP,ROOT/'speaker-changes.json')
            doc,candidate=run('validated anchor count',loc='meeting',flags=('--detail','efficient'),cache=cache)
            result=matched_score(doc,words)
            assert row['reference']==candidate['reference'] and row['wer']==candidate['wer']
            print('SPEAKER_CANDIDATE',json.dumps(dict(meeting=meeting,kind=kind,**result,wer=candidate['wer'])),flush=True)
            print('SPEAKER_DELTA',json.dumps(dict(meeting=meeting,kind=kind,percentagePoints=round(result['accuracy']-baseline['accuracy'],2),
              correctDelta=result['correct']-baseline['correct'],labelDelta=result['labels']-baseline['labels'])),flush=True)
        finally:
            (APP/'engine/run.py').write_bytes(saved)
            for path in added:path.unlink(missing_ok=True)
if __name__=='__main__':
    models()
    which=os.getenv('QA_SET','a')
    cases=[('ES2007a','balanced')] if which=='a' else [('ES2014a','balanced')]
    for meeting,kind in cases:case(meeting,kind)
