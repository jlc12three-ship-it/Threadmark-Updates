"""Recording-local, duration-matched voice calibration for short English replies.

A lexical backchannel only selects a possible check. No text chooses its
speaker. Mixed clips are withheld; separation of simultaneous voices is a
separate problem. Calibration uses disjoint existing reference turns, not
ground truth and never cross-recording identifiers.
"""
from collections import Counter
import numpy as np
from phrase_review import _speech_token
from refine_short_turns import embedding
from transcription_overlap import SAMPLE_RATE, REPLIES
from speech_language import current
import voice_runtime

RATE=SAMPLE_RATE

def unit(x):
    n=float(np.linalg.norm(x))
    return x/n if np.isfinite(n) and n>1e-7 else None

def coverage(spans,a,b):
    return sum(max(0.,min(y,b)-max(x,a)) for x,y in spans if x<b and y>a)

def safe_embedding(extractor,audio,a,b):
    if not 0<=a<b<=len(audio)/RATE+.001:return None
    x=np.asarray(audio[round(a*RATE):round(b*RATE)],dtype="f4")
    if not len(x) or not np.isfinite(x).all() or np.var(x,dtype=np.float64)<1e-10:return None
    v=embedding(extractor,x)
    return unit(v) if v is not None and np.isfinite(v).all() else None

def choose(vector,profiles):
    s=profiles@vector
    order=np.argsort(s)
    return int(order[-1]),float(s[order[-1]]),float(s[order[-1]]-s[order[-2]])

def fit(rows,n,omit=None):
    profiles=[];banks=[]
    for speaker in range(n):
        examples=[v for k,who,_,_,v in rows if who==speaker and k!=omit]
        if len(examples)<3:return None,None
        matrix=np.stack(examples);centre=unit(matrix.mean(0))
        if centre is None:return None,None
        profiles.append(centre);banks.append(matrix)
    return np.stack(profiles),banks

def calibrate(rows,n):
    # Leave an entire reference turn out, not overlapping crops. Require
    # adequate per-speaker coverage and agreement at the target duration.
    if any(sum(who==i for _,who,*_ in rows)<4 for i in range(n)):return None
    trials=[]
    for key,who,_,_,v in rows:
        profiles,_=fit(rows,n,omit=key)
        if profiles is None:return None
        pick,confidence,margin=choose(v,profiles)
        trials.append((who,pick,confidence,margin))
    for gap in (.14,.18,.22,.26,.30):
        accepted=[t for t in trials if t[2]>=.38 and t[3]>=gap]
        if len(accepted)<max(8,round(.65*len(trials))):continue
        if sum(x[0]==x[1] for x in accepted)/len(accepted)<.96:continue
        by=Counter(x[0] for x in accepted)
        if any(by[i]<3 or sum(x[0]==i and x[1]==i for x in accepted)/by[i]<.90 for i in range(n)):continue
        return gap,len(accepted),len(trials)
    return None

def refine(audio,words,labels,reference,model,*,overlaps=(),activity=()):
    stats=dict(candidates=0,calibration=0,accepted=0,changed=0,withheld_overlap=0)
    if current()!="en" or reference is None or len(reference)<3:return labels,stats
    names,full,bank=reference
    if not 2<=len(names)<=5 or not bank or any(len(z)<4 for z in bank):return labels,stats
    targets=[]
    for i,w in enumerate(words):
        if not 0<i<len(words)-1 or not _speech_token(w):continue
        a,b=w["start"],w["end"];size=b-a
        token=w["text"].strip().lower().strip(".,?!…“”'\"")
        if token not in REPLIES or not .25<=size<=.85:continue
        existing=labels[i];prev=labels[i-1];following=labels[i+1]
        if not (existing is None or existing in names and prev==following==existing):continue
        before=words[i-1]["end"];after=words[i+1]["start"]
        if a-before<.035 or after-b<.035:continue
        left=max(before,a-.10,0.);right=min(after,b+.10,len(audio)/RATE)
        if coverage(overlaps,left,right)>.002:
            stats["withheld_overlap"]+=1
            continue
        if activity and coverage(activity,a,b)<.65*size:continue
        group="brief" if size<.47 else "normal"
        targets.append((i,a,b,left,right,group))
    if not targets:return labels,stats
    stats["candidates"]=len(targets)
    if len(targets)>24:targets=[targets[j] for j in np.linspace(0,len(targets)-1,24,dtype=int)]
    engine=voice_runtime.extractor(model)
    output=list(labels)
    for group,width in (("brief",.40),("normal",.68)):
        selected=[x for x in targets if x[-1]==group]
        if not selected:continue
        rows=[]
        for who,refs in enumerate(bank):
            for k in np.linspace(0,len(refs)-1,min(8,len(refs)),dtype=int):
                a,b,_=refs[k]
                if b-a<1.5 or coverage(overlaps,a,b)>.005:continue
                pos=(a+b-width)/2
                if activity and coverage(activity,pos,pos+width)<.75*width:
                    choices=np.linspace(a+.12,b-width-.12,5)
                    pos=max(choices,key=lambda x:coverage(activity,x,x+width))
                    if coverage(activity,pos,pos+width)<.75*width:continue
                if any(pos+width>l-.15 and pos<r+.15 for _,_,_,l,r,_ in selected):continue
                v=safe_embedding(engine,audio,pos,pos+width)
                if v is not None:rows.append(((who,int(k)),who,pos,pos+width,v))
        gate=calibrate(rows,len(names))
        if gate is None:continue
        gap,passed,total=gate
        stats["calibration"]+=passed
        for i,a,b,left,right,_ in selected:
            independent=[t for t in rows if t[3]<=left-.15 or t[2]>=right+.15]
            profiles,banks=fit(independent,len(names))
            if profiles is None:continue
            x=safe_embedding(engine,audio,a,b);y=safe_embedding(engine,audio,left,right)
            if x is None or y is None:continue
            x1,xf,xg=choose(x,profiles);y1,yf,yg=choose(y,profiles)
            v=unit(x+y)
            if v is None:continue
            f,ff,fg=choose(v,full)
            if not(x1==y1==f and min(xf,yf)>=.42 and min(xg,yg)>=max(gap,.18) and ff>=.38 and fg>=.16):continue
            if np.count_nonzero(np.minimum(banks[x1]@x,banks[x1]@y)>=.32)<3:continue
            name=names[x1];prior=labels[i]
            if name==prior:continue
            # Correct an existing known label only with a larger margin;
            # unclear replies can be suggested at the calibrated minimum.
            if prior is not None and (min(xf,yf)<.50 or min(xg,yg)<max(gap+.06,.28) or fg<.25):continue
            output[i]=name;words[i]["check_voice"]=True
            stats["accepted"]+=1;stats["changed"]+=prior is not None
    return output,stats
