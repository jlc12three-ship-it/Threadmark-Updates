"""Independent reproduction of project word/speaker metrics for isolated research."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from scoring import tokens,reference_rows,hypothesis_rows,diagnose
from nano_engine import edits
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
                countEvidence=doc['evidence'].get('speakerCount'),dominantEvidence=doc['evidence'].get('dominantVoice'))


def score(ref,doc):
    a=sorted({w[3] for w in ref});b=sorted({s["speaker"] for s in doc["segments"]})
    x=[tokens(" ".join(w[2] for w in ref if w[3]==n)) for n in a]
    y=[tokens(" ".join(s["text"] for s in doc["segments"] if s["speaker"]==n)) for n in b]
    n=max(len(x),len(y));reference=sum(map(len,x));x += [[]]*(n-len(x));y += [[]]*(n-len(y))
    cost=np.array([[edits(i,j) for j in y] for i in x]);i,j=linear_sum_assignment(cost)
    cp=int(cost[i,j].sum());raw=diagnose(reference_rows(ref),hypothesis_rows(doc))
    return dict(reference=reference,wer=round(raw["wer"],2),edits=sum(raw["edits"].get(k,0) for k in ("insertions","deletions","substitutions")),
                editTypes=raw["edits"],speaker=matched_score(doc,ref),cpWER=round(100*cp/reference,2))
