"""Private aggregate scoring diagnostics. Never influence planner inputs."""
from collections import Counter
import numpy as np
from scoring import overlapping

def edit_events(reference,hypothesis):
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
    total=Counter();events=[]
    i,j=n,m
    while i or j:
        mode=int(directions[i,j])
        if mode==2:
            total["insertions"]+=1;events.append(("insertions",sum(hypothesis[j-1][1:3])/2));j-=1;continue
        key="overlap" if labels[i-1] else "exclusive"
        if mode==1:
            total["deletions"]+=1;events.append(("deletions",sum(reference[i-1][1:3])/2));by[key]["deletions"]+=1;i-=1;continue
        if reference[i-1][0]!=hypothesis[j-1][0]:
            total["substitutions"]+=1;events.append(("substitutions",sum(reference[i-1][1:3])/2));by[key]["substitutions"]+=1
        else:by[key]["correct"]+=1;total["correct"]+=1
        i-=1;j-=1
    err=sum(total[k] for k in ("insertions","deletions","substitutions"))
    assert err==prev[m] and total["correct"]+total["deletions"]+total["substitutions"]==n
    assert len(events)==err
    return events
