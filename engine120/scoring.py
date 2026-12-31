"""Diagnostic decomposition of raw meeting WER, independent of recognizer output.

References contain human word-level time/anonymous speaker labels. We score
every labeled word, including overlaps and disfluencies. Reference data never
enters ASR or speaker recovery.
"""
from collections import Counter
import re
from bisect import bisect_left
import numpy as np

def tokens(text):
    return re.findall(r"[^\W_]+",text.casefold())

def reference_rows(words):
    return [(t,a,b,s) for a,b,w,s in words for t in tokens(w)]

def hypothesis_rows(doc):
    return [(t,w["start"],w["end"],s["speaker"]) for s in doc["segments"] for w in s["words"] for t in tokens(w["text"])]

def overlapping(rows):
    """Mark words at least 30 ms co-active with a different reference speaker."""
    order=sorted(range(len(rows)),key=lambda i:rows[i][1])
    labels=[False]*len(rows)
    active=[]
    for i in order:
        _,a,b,s=rows[i]
        active=[j for j in active if rows[j][2]>a+.03]
        for j in active:
            _,x,y,t=rows[j]
            if s!=t and min(b,y)-max(a,x)>=.03:labels[i]=labels[j]=True
        if b-a>=.03:active.append(i)
    return labels

def diagnose(reference,hypothesis):
    """Levenshtein edits. Stable tie-break encourages closer timed matches."""
    n,m=len(reference),len(hypothesis)
    # Rows extend for long recordings but bounded to the QA evaluation length.
    if n*m>20_000_000:raise ValueError("Use fixed reference excerpts for diagnostics")
    directions=np.empty((n+1,m+1),dtype=np.uint8)
    directions[0,:]=2;directions[:,0]=1;directions[0,0]=0
    prev=np.arange(m+1,dtype=np.int32)
    prev_cost=np.zeros(m+1)
    for i in range(1,n+1):
        cur=np.empty(m+1,dtype=np.int32);cur[0]=i
        cost=np.empty(m+1);cost[0]=0
        token,a,b,s=reference[i-1]
        for j in range(1,m+1):
            other,x,y,t=hypothesis[j-1]
            d=int(token!=other)
            # Prefer acoustically plausible matches when edit count ties.
            choices=((int(prev[j-1])+d,float(prev_cost[j-1])+min(2,abs((a+b-x-y)/2)),0),
                     (int(prev[j])+1,float(prev_cost[j]),1),
                     (int(cur[j-1])+1,float(cost[j-1]),2))
            v,c,k=min(choices);cur[j]=v;cost[j]=c;directions[i,j]=k
        prev,prev_cost=cur,cost
    labels=overlapping(reference)
    by={k:Counter(reference=sum(x==v for x in labels)) for k,v in (("overlap",True),("exclusive",False))}
    total=Counter()
    i,j=n,m
    while i or j:
        mode=int(directions[i,j])
        if mode==2:
            total["insertions"]+=1;j-=1;continue
        key="overlap" if labels[i-1] else "exclusive"
        if mode==1:
            total["deletions"]+=1;by[key]["deletions"]+=1;i-=1;continue
        if reference[i-1][0]!=hypothesis[j-1][0]:
            total["substitutions"]+=1;by[key]["substitutions"]+=1
        else:by[key]["correct"]+=1;total["correct"]+=1
        i-=1;j-=1
    err=sum(total[k] for k in ("insertions","deletions","substitutions"))
    assert err==prev[m] and total["correct"]+total["deletions"]+total["substitutions"]==n
    return dict(reference=n,hypothesis=m,wer=100*err/max(1,n),edits=dict(total),categories={k:dict(v) for k,v in by.items()})

if __name__=="__main__":
    ref=[("i",0,.2,"A"),("think",.2,.5,"A"),("yes",.3,.45,"B"),("so",.5,.8,"A")]
    hyp=[("i",0,.2,"X"),("thought",.2,.5,"X"),("so",.5,.8,"X"),("okay",.8,1.,"Y")]
    d=diagnose(ref,hyp)
    assert d["wer"]==75 and d["edits"]["substitutions"]+d["edits"]["deletions"]+d["edits"].get("insertions",0)==3
    assert d["categories"]["overlap"]["reference"]==2
    assert not overlapping([("one",0,.2,"A"),("two",.2,.4,"B")])[0]
    print("PASS raw error and overlap decomposition")
