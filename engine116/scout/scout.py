"""Experimental anonymous overlap scout. Output evidence only, never speaker IDs.

A local detector's ID is meaningful only inside its own view. We intersect
two independently shifted observations, clip to active speech and limit work
to places where the primary diarizer already suggests a difficult handoff.
Not part of the production engine until held-out quality gates pass.
"""
from collections import defaultdict
import numpy as np
DT=.05

def mask(spans,n):
    out=np.zeros(n,dtype=bool)
    for a,b in spans:
        a=max(0,a);b=min(n*DT,b)
        if b<=a:continue
        left=max(0,round(a/DT));right=min(n,max(round(b/DT),left+1))
        if right>left:out[left:right]=True
    return out

def overlap(turns,n):
    tracks=defaultdict(list)
    for a,b,who in turns:
        if who is not None:tracks[who].append((a,b))
    counts=np.zeros(n,dtype=np.int16)
    for rows in tracks.values():counts+=mask(rows,n)
    return counts>=2

def spans(bits):
    edges=np.flatnonzero(np.diff(np.r_[False,bits,False])).reshape(-1,2)
    return [(round(a*DT,3),round(b*DT,3)) for a,b in edges]

def sites(turns,prior,active,duration,budget=12):
    if len({t[2] for t in turns if t[2] is not None})<2:return []
    choices=[]
    # A gap in existing overlap between two adjacent overlap islands is a
    # distinct topology from an ordinary start/stop. Revisit the missing gap.
    old=spans(prior)
    for (_,left),(right,_) in zip(old,old[1:]):
        if .15<=right-left<=1.5 and active[round(left/DT):round(right/DT)].mean()>=.85:
            choices.append((2,(left+right)/2,.5*(right-left)+.15))
    # Near-boundary handoffs: require two different native tracks, clear solo
    # anchors and speech continuously supporting the handoff; not a silence.
    ordered=sorted(turns)
    for (a,b,left),(c,d,right) in zip(ordered,ordered[1:]):
        if (left is None or right is None or left==right or not -.25<=c-b<=.55
                or min(b-a,d-c)<.95):continue
        center=(b+c)/2
        before=round(max(0,center-.25)/DT);after=round(min(duration,center+.25)/DT)
        if after>before and active[before:after].mean()>=.8:
            choices.append((1,center,.85))
    selected=[]
    for priority,center,radius in sorted(choices,key=lambda x:(-x[0],x[1])):
        if center<.5 or center>duration-.5 or any(abs(center-x[0])<1.5 for x in selected):continue
        selected.append((center,radius))
        if len(selected)>=budget:break
    return selected

def discover(turns,activity,duration,view,budget=12):
    """view(origin_seconds,length_seconds) -> independent (start,end,id) rows."""
    n=round(duration/DT);active=mask(activity,n);prior=overlap(turns,n)
    new=np.zeros(n,dtype=bool);cases=sites(turns,prior,active,duration,budget)
    for center,radius in cases:
        origin1=round(center-3,3);origin2=round(center-6,3)
        first=overlap(view(origin1,8),n)
        second=overlap(view(origin2,12),n)
        # Do not merge local IDs; intersection is only an anonymous event.
        region=mask([(center-radius,center+radius)],n)
        proposed=first&second&active&region&~prior
        # Minimum independent support 150ms; isolated frames are not evidence.
        for a,b in spans(proposed):
            if b-a>=.15-1e-6:new|=mask([(a,b)],n)
    return prior,new,cases
