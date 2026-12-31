"""Bounded acoustic verification capsules. No reference or user data.
Only disputed, exclusive speech is eligible for lexical edits.
Native verifier words must fit inside one original audio slice.
"""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"engine120"),str(ROOT/"engine121"),str(ROOT/"engine122")]
import math
import numpy as np
from lattice import key,mid,width,intersection,clear_speaker,word_support,match
SR=16000
def exclusive(a,b,who,turns):
    if who is None or b<=a:return False
    if any(t["speaker"]!=who and min(b,t["end"])-max(a,t["start"])>=.045 for t in turns):return False
    return word_support(dict(start=a,end=b),turns).get(who,0)>=.65
def select(draft,conditioned,turns,length,budget=.15):
    """Return nonoverlapping original windows, including all context,
    bounded by both source audio and the serialized capsule duration."""
    if not 0<=budget<=.25 or length<=0:raise ValueError("invalid budget")
    d=sorted(draft,key=lambda w:w["start"]);c=sorted(conditioned,key=lambda w:w["start"])
    a,b=match(d,c,turns)
    events=[]
    for rows,used,is_cond in ((d,a,False),(c,b,True)):
        for i,w in enumerate(rows):
            if i in used or not key(w) or not .035<=width(w)<=1.8:continue
            who=w.get("speaker") if is_cond else clear_speaker(w,turns)
            if not exclusive(w["start"],w["end"],who,turns):continue
            events.append((max(0.,w["start"]-.55),min(length,w["end"]+.55),
                           len(key(w))*(1.3 if is_cond else 1.0)))
    groups=[]
    for l,r,weight in sorted(events):
        if groups and l<=groups[-1][1]+.30 and max(r,groups[-1][1])-groups[-1][0]<=4.5:
            a0,b0,v=groups[-1];groups[-1]=(a0,max(b0,r),v+weight)
        else:groups.append((l,r,weight))
    selected=[];samples=0;capsule=0;max_source=int(length*SR*budget);max_capsule=min(28*SR,int(length*SR*(budget+.04)))
    sep=int(.45*SR)
    for a,b,weight in sorted(groups,key=lambda x:(-x[2]/max(.2,x[1]-x[0]),x[0])):
        l=max(0,int(math.floor(a*SR)));r=min(int(length*SR),int(math.ceil(b*SR)))
        n=r-l
        if n<=0 or samples+n>max_source or capsule+n+(sep if selected else 0)>max_capsule:continue
        if any(min(r,y)-max(l,x)>0 for x,y in selected):continue
        capsule+=n+(sep if selected else 0);samples+=n;selected.append((l,r))
    return sorted(selected),dict(events=len(events),proposals=len(groups),selected=len(selected),sourceSeconds=samples/SR,capsuleSeconds=capsule/SR)
def pack(audio,windows):
    separator=np.zeros(int(.45*SR),dtype=np.float32);pieces=[];maps=[];cursor=0
    for a,b in windows:
        if not 0<=a<b<=len(audio):raise ValueError("bad original interval")
        if pieces:pieces.append(separator);cursor+=len(separator)
        samples=np.asarray(audio[a:b],dtype=np.float32);pieces.append(samples);maps.append((cursor,cursor+len(samples),a,b));cursor+=len(samples)
    return (np.concatenate(pieces) if pieces else np.empty(0,dtype=np.float32)),maps
def unpack(readings,maps,turns):
    """Use actual observed timings; reject boundary-spanning hypotheses."""
    out=[];rejected=0
    for w in readings:
        a=float(w["start"])*SR;b=float(w["end"])*SR;prob=float(w["probability"])
        if not all(math.isfinite(v) for v in (a,b,prob)) or b<=a or not 0<=prob<=1:rejected+=1;continue
        hits=[(l,r,s,e) for l,r,s,e in maps if l<=a<b<=r]
        if len(hits)!=1:rejected+=1;continue
        l,r,s,e=hits[0]
        x=dict(w,start=(s+a-l)/SR,end=(s+b-l)/SR)
        x["speaker"]=clear_speaker(x,turns);out.append(x)
    return out,rejected
def unique_confirmation(w,readings,delta=.45):
    good=[v for v in readings if key(v)==key(w) and abs(mid(v)-mid(w))<=delta and
          v["probability"]>=.60 and v.get("speaker")==w.get("speaker")]
    return good[0] if len(good)==1 else None
def correct(primary,conditioned,verifier,turns,windows):
    """Agreeing conditional+independent acoustic words can replace or add,
    retaining the prior reading as an alternative. No pure deletion."""
    p=sorted([dict(w) for w in primary],key=lambda w:w["start"]);c=sorted(conditioned,key=lambda w:w["start"])
    a,b=match(p,c,turns);plans=[];alternatives=[];used_p=set();used_v=set();stats=dict(replaced=0,added=0,retained=0)
    for j,w in enumerate(c):
        if j in b or not key(w) or not .035<=width(w)<=1.8:continue
        who=w.get("speaker")
        if not exclusive(w["start"],w["end"],who,turns):continue
        if not any(l/SR<=w["start"]<=w["end"]<=r/SR for l,r in windows):continue
        v=unique_confirmation(w,verifier)
        if v is None or id(v) in used_v:continue
        if not exclusive(min(w["start"],v["start"]),max(w["end"],v["end"]),who,turns):continue
        near=[(i,u) for i,u in enumerate(p) if key(u) and abs(mid(u)-mid(w))<=.8]
        if any(key(u)==key(w) and abs(mid(u)-mid(w))<=.60 for _,u in near):continue
        competitors=[(i,u) for i,u in near if intersection(u,w)>.045 or abs(u["start"]-w["start"])<.14]
        if any(u.get("speaker") not in (None,who) for _,u in competitors):continue
        if len(competitors)>1:continue
        if competitors:
            i,u=competitors[0]
            if i in a or i in used_p or len(key(w))<len(key(u)):continue
            tmp=dict(u,speaker=who)
            if unique_confirmation(tmp,verifier) is not None:continue
            if not exclusive(min(u["start"],w["start"]),max(u["end"],w["end"]),who,turns):continue
            plans.append((i,w));used_p.add(i);used_v.add(id(v))
            alternatives.append(dict(original=u,corrected=w,reason="two acoustic paths agree"))
            stats["replaced"]+=1
        else:
            # The independent recognizer must support this unrepresented
            # acoustic word, not just a correlated model's insertion.
            if any(intersection(w,z)>.045 or (key(w)==key(z) and abs(mid(w)-mid(z))<.6) for _,z in plans):continue
            plans.append((None,w));used_v.add(id(v));stats["added"]+=1
    out=list(p)
    for i,w in plans:
        if i is not None:out[i]=dict(w)
        else:out.append(dict(w))
    assert sum(len(key(w)) for w in out)>=sum(len(key(w)) for w in p)
    out.sort(key=lambda w:(w["start"],-1 if w.get("speaker") is None else w["speaker"]))
    return out,alternatives,stats
def verify_audio(audio,primary,draft,conditioned,turns,read,budget=.15):
    windows,stats=select(draft,conditioned,turns,len(audio)/SR,budget)
    if not windows:return primary,[],stats|dict(replaced=0,added=0,verifierWords=0,rejected=0)
    montage,maps=pack(audio,windows)
    observed,rejected=unpack(read(montage),maps,turns)
    out,alt,changes=correct(primary,conditioned,observed,turns,windows)
    return out,alt,stats|changes|dict(verifierWords=len(observed),rejected=rejected)
def test():
    def w(a,b,text,s=0,prob=.92):return dict(start=a,end=b,text=text,speaker=s,probability=prob)
    turns=[w(0,8,"",0)]
    d=[w(1,1.2,"I"),w(1.3,1.5,"know"),w(1.6,1.8,"this")]
    c=[w(1,1.2,"I"),w(1.3,1.5,"own"),w(1.6,1.8,"this")]
    result,alt,st=correct(d,c,c,turns,[(0,SR*3)])
    assert [x["text"] for x in result]==["I","own","this"] and len(alt)==1 and st["replaced"]==1
    result,alt,st=correct(d,c,d,turns,[(0,SR*3)])
    assert result==d and not alt
    result,alt,st=correct(d,c,c,turns+[w(1.3,1.5,"",1)],[(0,SR*3)])
    assert result==d and not alt
    audio=np.zeros(12*SR,dtype=np.float32)
    mono,maps=pack(audio,[(SR,2*SR),(5*SR,6*SR)])
    out,rej=unpack([w(.3,.5,"first"),w(.9,1.7,"cross"),w(1.55,1.75,"second")],maps,turns)
    assert len(out)==2 and rej==1 and abs(out[1]["start"]-5.10)<.001
    win,st=select(d,c,turns,12,budget=.15)
    assert st["sourceSeconds"]<=12*.15 and st["capsuleSeconds"]<=12*.19
    print("PASS bounded capsule mapping, cross-boundary veto, two-acoustic substitution, overlap veto and no pure deletion")
if __name__=="__main__":test()
