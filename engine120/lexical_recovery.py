"""Research-only independent lexical agreement for local missing speech.

No reference transcript, speaker annotation, or ground truth enters proposals.
No replacement, no deletion, no automatic named attribution.
"""
import re

def token(text):
    t=re.findall(r"[^\W_]+",text.casefold())
    return t[0] if len(t)==1 else None

def intersects(a,b,c,d):
    return max(0.,min(b,d)-max(a,c))

def propose(native,onsets,observed,activity,region,offset=0.,allow_overlap=False):
    proposals=[]
    lo,hi=region
    for w in native:
        t=token(w["text"]);a=w["start"]+offset;b=w["end"]+offset
        if (t is None or not .07<=b-a<=1.4 or w.get("probability",0)<.72
                or not lo-.08<=a<=b<=hi+.08):continue
        if sum(intersects(a,b,x+offset,y+offset) for x,y in activity)<.60*(b-a):continue
        # A second recognizer must agree uniquely, not just on text anywhere.
        agree=[z for z in onsets if token(z[0])==t and abs(z[1]+offset-a)<=.26]
        if len(agree)!=1:continue
        if sum(token(z["text"])==t and abs(z["start"]-agree[0][1])<=.26 for z in native)!=1:continue
        if any((token(z["text"])==t and abs((a+b-z["start"]-z["end"])/2)<.48)
                or (not allow_overlap and intersects(a,b,z["start"],z["end"])>.035)
                for z in observed+proposals):continue
        proposals.append(dict(text=w["text"],start=a,end=b,probability=w["probability"]))
    return proposals

def windows(regions,duration,*,cap=5,context=1.5):
    """Time-distributed cap, fixed before loading any human annotations."""
    rows=[]
    for a,b in regions:
        if not .24<=b-a<=4.:continue
        x=max(0,a-context);y=min(duration,b+context)
        if y-x>=1. and y-x<=7.:rows.append((a,b,x,y))
    if len(rows)>cap:rows=[rows[round(i*(len(rows)-1)/(cap-1))] for i in range(cap)]
    chosen=[]
    for r in rows:
        if any(intersects(r[2],r[3],s[2],s[3])>1.5 for s in chosen):continue
        if sum(q[3]-q[2] for q in chosen)+r[3]-r[2]<=31.9:chosen.append(r)
    return chosen
