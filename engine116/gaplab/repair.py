"""Experimental bounded native gap recovery. Never remove or alter first-pass words.

Two shifted native views must agree on the full lexical sequence inside a
single uncovered VAD span. Nearby recognized words serve as timing anchors.
The caller retains its released full-window fallback if the evidence fails.
"""
from itertools import pairwise
import math
import numpy as np

RATE=16000

def mid(w):return (w['start']+w['end'])/2

def recover(audio, start, stop, words, gaps, live, read, lexical, uncovered):
    if len(gaps)!=1 or not words:return None
    left,right=gaps[0]
    if not 2<=right-left<=5.5 or not start<=left<right<=stop:return None
    prior=[w for w in words if w['end']<=left+.03 and lexical(w['text'])]
    after=[w for w in words if w['start']>=right-.03 and lexical(w['text'])]
    anchors=[]
    if prior and left-prior[-1]['end']<=1.1:anchors.append(prior[-1])
    if after and after[0]['start']-right<=1.1:anchors.append(after[0])
    if not anchors:return None
    # Account for a recognized neighbor's duration and add context around it.
    a=min([left]+[w['start'] for w in anchors]);b=max([right]+[w['end'] for w in anchors])
    starts=[max(start,a-.65),max(start,a-1.45)]
    ends=[min(stop,b+1.45),min(stop,b+.65)]
    slices=[(round(x*RATE),round(y*RATE)) for x,y in zip(starts,ends)]
    if slices[0]==slices[1] or any(y-x>9*RATE or y<=x for x,y in slices):return None
    # No added words unless each view retains the lexical anchors in position.
    views=[]
    for lo,hi in slices:
        clip=audio[lo:hi]
        if not len(clip) or not np.isfinite(clip).all():return None
        rows=[dict(w,start=round(w['start']+lo/RATE,3),end=round(w['end']+lo/RATE,3)) for w in read(clip)]
        if any(not any(lexical(w['text'])==lexical(t['text']) and abs(mid(w)-mid(t))<=.28
                       and w['probability']>=.50 for w in rows) for t in anchors):return None
        inside=[w for w in rows if left<=mid(w)<=right and lexical(w['text'])]
        if not 2<=len(inside)<=20:return None
        if any(w['start']<left-.10 or w['end']>right+.10 or w['end']<=w['start']
               or w['probability']<.55 or not all(math.isfinite(w[k]) for k in ('start','end','probability')) for w in inside):return None
        views.append(inside)
    first,second=views
    if len(first)!=len(second):return None
    if any(lexical(x['text'])!=lexical(y['text']) or abs(mid(x)-mid(y))>.22 for x,y in zip(first,second)):return None
    # No overlap with recognized words, no duplicates on edges, no synthetic
    # timestamps. Preserve exactly the first contextual reading's clock.
    if any(min(w['end'],t['end'])-max(w['start'],t['start'])>.03 for w in first for t in words):return None
    if prior and lexical(first[0]['text'])==lexical(prior[-1]['text']):return None
    if after and lexical(first[-1]['text'])==lexical(after[0]['text']):return None
    if any(x['end']>y['start']+.03 for x,y in pairwise(first)):return None
    additions=[dict(w,text=' '+w['text'].strip(),check_text=True) for w in first]
    joined=sorted(words+additions,key=lambda w:(w['start'],w['end']))
    before=sum(b-a for a,b in gaps)
    remaining=sum(b-a for a,b in uncovered(joined,live))
    if before-remaining<1.0:return None
    return joined
