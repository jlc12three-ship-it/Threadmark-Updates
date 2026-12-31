"""Provisional subthreshold co-speech activity, only as a recovery hint.
No new identities. No modification to original primary exclusive words.
All added words must have actual CTC observations and confidence.
"""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/p) for p in ('engine123','engine122','engine121','engine120')]
import numpy as np
from posterior158 import checked
from packed_target_plan import intervals
from lattice import key,mid,width,word_support,intersection
from local_overlap_fusion import overlap,conflict
SR=16000;RAW=160
def provisional(raw,turns,length,mode='anchored'):
    p=checked(raw,length,turns)
    labels=sorted({q['speaker'] for q in turns})
    if len(labels)<2:return list(turns),[],dict(proposedSpans=0,proposedSeconds=0.)
    n=(length+RAW-1)//RAW
    p=np.pad(p,((0,max(0,n-len(p))),(0,0)))[:n]
    t=(np.arange(n)+.5)*RAW/SR
    binary=np.zeros((len(labels),n),bool)
    for q in turns:binary[labels.index(q['speaker'])]|=(t>=q['start'])&(t<q['end'])
    spans=[];counts=binary.sum(axis=0)
    for i,who in enumerate(labels):
        own=binary[i];other=(counts-own)>0
        soft=p[:,who]
        # Native turns remain immutable; hints require genuine same-ID
        # posterior evidence AND a different hard-active speaker.
        for a,b in intervals((~own)&other&(soft>=.22)):
            duration=(b-a)*RAW/SR;peak=float(np.max(soft[a:b]));mean=float(np.mean(soft[a:b]))
            near=own[max(0,a-40):min(n,b+40)].any()
            if duration<.07 or duration>1.5 or mean<.27 or peak<.32:continue
            if not near and (mode=='anchored' or duration<.18 or peak<.40):continue
            spans.append(dict(start=a*RAW/SR,end=min(length,b*RAW)/SR,speaker=who))
    assert all(s['speaker'] in labels and 0<=s['start']<s['end']<=length/SR for s in spans)
    return list(turns)+spans,spans,dict(proposedSpans=len(spans),proposedSeconds=sum(x['end']-x['start'] for x in spans))
def additions(old,words,original,expanded,hints,strict=True):
    out=list(old);new=[];rejected=0
    for w in sorted(words,key=lambda q:(q['start'],q['end'],q['speaker'])):
        if overlap(w,original) or not overlap(w,expanded) or not key(w) or not .035<=width(w)<=1.6:continue
        if not any(q['speaker']==w['speaker'] and q['start']<=mid(w)<=q['end'] for q in hints):continue
        c=w.get('jointConfidence',{})
        if c.get('minP',0.)<(.30 if strict else .20) or c.get('meanP',0.)<(.70 if strict else .55):rejected+=1;continue
        if any(key(q)==key(w) and abs(mid(q)-mid(w))<=.40 for q in out):rejected+=1;continue
        if any(q.get('speaker') in (None,w['speaker']) and conflict(w,q) for q in out):rejected+=1;continue
        if not any(q.get('speaker') not in (None,w['speaker']) and intersection(q,w)>.025 and word_support(q,original).get(q['speaker'],0.)>=.6 for q in old):rejected+=1;continue
        # Add only a genuine distinct candidate; never relabel or replace
        # any existing exclusive or overlap hypothesis for this hint.
        new.append(w);out.append(w)
    assert all(a is b for a,b in zip(out,old))
    return sorted(out,key=lambda q:(q['start'],q['end'],q['speaker'] if q.get('speaker') is not None else -1)),new,dict(added=len(new),rejected=rejected)
def test():
    turns=[dict(start=0.,end=2.,speaker=0),dict(start=.2,end=.5,speaker=1)]
    p=np.zeros((200,2));p[:,0]=.9;p[20:50,1]=.9;p[50:65,1]=.34;p[120:140,1]=.41
    raw=dict(rawActivity10ms=p.tolist())
    ext,hints,st=provisional(raw,turns,2*SR,'anchored')
    assert len(hints)==1 and hints[0]['speaker']==1
    ext2,h2,_=provisional(raw,turns,2*SR,'strong')
    assert len(h2)==2 and ext2[:2]==turns
    primary=[dict(text='word',start=.50,end=.66,speaker=0)]
    w=dict(text='yes',start=.53,end=.65,speaker=1,jointConfidence=dict(minP=.8,meanP=.9,count=2))
    out,new,st=additions(primary,[w],turns,ext,hints)
    assert len(new)==1 and primary[0] in out and len(out)==2
    assert not additions(primary,[dict(w,text='word')],turns,ext,hints)[1]
    assert not additions(primary,[dict(w,jointConfidence=dict(minP=.1,meanP=.4))],turns,ext,hints)[1]
    print('WEAK190_TESTS_PASS',flush=True)
if __name__=='__main__':test()
