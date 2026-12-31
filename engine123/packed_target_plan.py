"""Rank missing target voices, then pack only actual source windows.

Planning depends on native speaker activity, primary acoustic words and PCM
energy. A pack contains disjoint real windows of ONE target speaker, padded
to the model's native 80ms clock. A clear enrollment excerpt is optional.
No reference text, labels, or human correction enters the planner.
"""
from pathlib import Path
from collections import defaultdict
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/p) for p in ("engine123","engine122","engine121","engine120")]
from lattice import key,mid
SR=16000;FRAME=320;HOP=1280;PRIME=16*HOP;GUARD=5*HOP;MAX_PACK=18*SR


def intervals(m):
    ix=np.flatnonzero(np.diff(np.r_[False,np.asarray(m,dtype=bool),False]))
    return [(int(a),int(b)) for a,b in ix.reshape(-1,2)]


def join(spans,gap=0):
    out=[]
    for a,b in sorted((int(a),int(b)) for a,b in spans if b>a):
        if out and a<=out[-1][1]+gap:
            out[-1]=(out[-1][0],max(out[-1][1],b))
        else:out.append((a,b))
    return out


def raster(turns,length,labels):
    t=(np.arange((length+FRAME-1)//FRAME)*FRAME+FRAME/2)/SR
    rows=np.zeros((len(labels),len(t)),bool)
    for q in turns:
        if q["speaker"] in labels:
            rows[labels.index(q["speaker"])]|=(t>=q["start"])&(t<q["end"])
    return rows


def pad(n):
    return (int(n)+HOP-1)//HOP*HOP


def pack_rows(rows,length):
    """Combine overlapping context instead of paying twice for it.

    Conservatively reserve a single primer/guard per pack, even if no usable
    primer exists. The actual decoder charges only actual input samples.
    """
    by=defaultdict(list)
    for j in rows:by[j["speaker"]].append(j)
    packs=[]
    for who,items in sorted(by.items()):
        pieces=[]
        for j in sorted(items,key=lambda x:x["window"]):
            l,r=j["window"]
            if pieces and l<=pieces[-1]["window"][1]+int(.16*SR):
                p=pieces[-1];p["window"][1]=max(p["window"][1],r)
                p["cores"]=join(p["cores"]+[j["core"]])
            else:pieces.append(dict(window=[l,r],cores=[j["core"]]))
        current=[];used=PRIME+GUARD
        for piece in pieces:
            l,r=piece["window"];cost=pad(r-l)+(GUARD if current else 0)
            # A merged piece may be longer than the pack limit. Since
            # each proposal has bounded context, split at its core gaps
            # rather than silently truncating actual source audio.
            if pad(r-l)+PRIME+GUARD>MAX_PACK:raise ValueError("merged source span too long")
            if current and used+cost>MAX_PACK:
                packs.append(dict(speaker=who,pieces=current,reservedSamples=used))
                current=[];used=PRIME+GUARD;cost=pad(r-l)
            current.append(piece);used+=cost
        if current:packs.append(dict(speaker=who,pieces=current,reservedSamples=used))
    return packs


def plan(audio,turns,base,budget=.32,context="local",uncertainty=None,posterior=None):
    if context not in ("local","utterance","compact-risk","posterior-risk"):raise ValueError("unknown context policy")
    length=len(audio);labels=sorted({q["speaker"] for q in turns})
    if len(labels)<2:return dict(turns=[],packs=[]),dict(proposals=0,packs=0,reservedSeconds=0.)
    m=raster(turns,length,labels);count=m.sum(axis=0);n=m.shape[1]
    observed=np.zeros_like(m);unclear=np.zeros(n,bool)
    for w in base:
        if not key(w):continue
        a=max(0,int((w["start"]-.08)*SR/FRAME));b=min(n,int(np.ceil((w["end"]+.08)*SR/FRAME)))
        s=w.get("speaker")
        if s in labels:observed[labels.index(s),a:b]=True
        elif s is None:unclear[a:b]=True
    uncertain_target=np.zeros_like(m)
    for w in uncertainty or []:
        s=w.get('speaker')
        if s in labels:
            a=max(0,int(w['start']*SR/FRAME));b=min(n,int(np.ceil(w['end']*SR/FRAME)))
            uncertain_target[labels.index(s),a:b]=True
    # 10ms posteriors are area-averaged onto planner's 20ms bins.
    # Never change known speaker IDs or extend the source clock.
    prior=None;rates={}
    if context=='posterior-risk':
        p=np.asarray(posterior,dtype=np.float64)
        assert p.ndim==2 and p.shape[1]>max(labels) and np.isfinite(p).all()
        assert abs(len(p)*160-length)<=.5*SR and (p>=0).all() and (p<=1).all()
        p=np.pad(p,((0,max(0,2*n-len(p))),(0,0)))[:2*n]
        prior=p.reshape(n,2,p.shape[1]).mean(axis=1)
        for i,who in enumerate(labels):
            # Actual lexical anchors in exclusive turns estimate speaking
            # rate using only this recording, not reference transcripts.
            exclusive=m[i]&(count==1)
            words=sum(len(key(w)) for w in base if w.get('speaker')==who and exclusive[min(n-1,max(0,int(mid(w)*SR/FRAME)))])
            secs=exclusive.sum()*FRAME/SR
            rates[who]=float(np.clip(words/max(secs,1.),1.,4.8)) if secs>=2 else 2.4
    proposals=[]
    for i,who in enumerate(labels):
        active=m[i]&(count>=2)
        missing=active&~observed[i]
        # Include short co-speech regions, even if an unclear draft word
        # is present. Skip already well-covered dominant-voice intervals.
        for a,b in join(intervals(active),gap=5):
            while a<b:
                z=min(b,a+105)
                raw=active[a:z];gap=missing[a:z]
                need=int(gap.sum());ov=int(raw.sum());unc=int((raw&uncertain_target[i,a:z]).sum())
                deficit=0.
                if prior is not None:
                    pt=prior[a:z,who];competitor=np.max(np.delete(prior[a:z],who,axis=1),axis=1)
                    expected=float(np.sum(raw*pt))*FRAME/SR*rates[who]
                    got=sum(len(key(w)) for w in base if w.get('speaker')==who and a*FRAME/SR<=mid(w)<z*FRAME/SR)
                    deficit=max(0.,expected-got)/rates[who]
                if ov>=4 and (need>=3 or unc>=4 or deficit>=.14):
                    cl=max(0,a*FRAME-int(.06*SR));cr=min(length,z*FRAME+int(.06*SR))
                    margin=.62
                    if context=='compact-risk':
                        duration=(cr-cl)/SR
                        margin=.68 if duration<=.36 else .48 if duration<=.80 else .32
                    l=max(0,cl-int(margin*SR));r=min(length,cr+int(margin*SR))
                    if context=="utterance":
                        # Extend only through observed contiguous target activity.
                        aa=a;bb=z;limit=int(2.2*SR/FRAME)
                        while aa>max(0,a-limit) and m[i,aa-1]:aa-=1
                        while bb<min(n,z+limit) and m[i,bb]:bb+=1
                        l=max(0,min(l,aa*FRAME-int(.24*SR)))
                        r=min(length,max(r,bb*FRAME+int(.24*SR)))
                    risk=(need+.25*int((raw&unclear[a:z]).sum())+.08*ov+.55*unc)*FRAME/SR
                    # Prefer genuine uncovered target activity, but ensure
                    # a brief isolated interruption is not drowned by long
                    # dominant turns in the priority order.
                    if prior is not None:
                        pt=prior[a:z,who];competitor=np.max(np.delete(prior[a:z],who,axis=1),axis=1)
                        weight=.50+pt*(.50+.50*competitor)
                        risk=(float(np.sum(gap*weight))+.25*int((raw&unclear[a:z]).sum())+.08*ov)*FRAME/SR+.60*deficit
                    if ov<=16 and need/ov>=.65:risk+=.10
                    proposals.append((risk,dict(speaker=int(who),window=[int(l),int(r)],core=[int(cl),int(cr)])))
                a=z
    # Actual marginal cost of adding a target read, including any
    # overlapping context, padding, pack guard and one-time primer reserve.
    cap=int(length*budget);chosen=[];packs=[];spent=0
    remaining=proposals[:]
    while remaining:
        best=None
        for i,(risk,j) in enumerate(remaining):
            if any(q["speaker"]==j["speaker"] and min(q["core"][1],j["core"][1])>max(q["core"][0],j["core"][0]) for q in chosen):continue
            try:p=pack_rows(chosen+[j],length)
            except ValueError:continue
            cost=sum(q["reservedSamples"] for q in p)
            if cost>cap:continue
            rank=risk/(.08+max(0,cost-spent)/SR)
            if best is None or rank>best[0]:best=(rank,i,p,cost)
        if best is None:break
        _,i,p,spent=best;chosen.append(remaining.pop(i)[1]);packs=p
    en=np.mean(np.pad(audio,(0,n*FRAME-length)).reshape(n,FRAME)**2,axis=1)
    for p in packs:
        who=p["speaker"];i=labels.index(who);anchors=[]
        for a,b in intervals(m[i]&(count==1)):
            a+=6;b-=6
            if (b-a)*FRAME<PRIME:continue
            for q in range(a,b-PRIME//FRAME+1,8):
                l=q*FRAME;r=l+PRIME
                if any(min(r,z["window"][1]+GUARD)>max(l,z["window"][0]-GUARD) for z in p["pieces"]):continue
                # Native lexical evidence protects voice enrollment
                # from selecting a loud non-speech event.
                if not any(w.get("speaker")==who and key(w) and l/SR-.1<=mid(w)<=r/SR+.1 for w in base):continue
                level=float(np.mean(en[q:q+PRIME//FRAME]))
                if level>1e-7:anchors.append((level,l,r))
        p["primer"]=list(max(anchors)[1:]) if anchors else None
    plan=dict(turns=[[int(max(0,round(q["start"]*SR))),int(min(length,round(q["end"]*SR))),int(q["speaker"])] for q in turns if round(q["end"]*SR)>round(q["start"]*SR)],packs=packs)
    stats=dict(proposals=len(proposals),selected=len(chosen),packs=len(packs),
               reservedSeconds=spent/SR,primerPacks=sum(p["primer"] is not None for p in packs),
               targetCoreSeconds=sum(j["core"][1]-j["core"][0] for j in chosen)/SR)
    validate(plan,length,cap)
    return plan,stats


def validate(plan,length,cap):
    assert sum(p["reservedSamples"] for p in plan["packs"])<=cap
    for p in plan["packs"]:
        assert 0<=p["speaker"]<64 and p["reservedSamples"]<=MAX_PACK
        prior=-1
        for q in p["pieces"]:
            l,r=q["window"];assert 0<=l<r<=length and l>=prior
            assert q["cores"] and all(l<=a<b<=r for a,b in q["cores"])
            prior=r
        if p["primer"]:
            a,b=p["primer"];assert 0<=a<b<=length and b-a==PRIME
            assert all(b<=q["window"][0] or a>=q["window"][1] for q in p["pieces"])


def test():
    x=np.ones(20*SR,dtype=np.float32)*.04
    turns=[dict(start=0.,end=7.,speaker=0),dict(start=7.,end=10.,speaker=1),
           dict(start=11.,end=18.,speaker=0),dict(start=12.,end=12.2,speaker=1),
           dict(start=13.,end=13.4,speaker=1)]
    base=[dict(start=7.2,end=7.5,text="hello",speaker=1),
          dict(start=12.,end=12.2,text="one",speaker=0),
          dict(start=13.,end=13.4,text="two",speaker=0)]
    p,s=plan(x,turns,base,.5)
    assert p["packs"] and any(q["speaker"]==1 and q["primer"] for q in p["packs"])
    assert all(q["speaker"]==1 for q in p["packs"])
    assert s["reservedSeconds"]<=10
    assert sum(len(z["cores"]) for q in p["packs"] for z in q["pieces"])>=2
    p2,s2=plan(x,turns,base,.5,context="utterance")
    assert p2["packs"] and s2["reservedSeconds"]<=10
    print("PACKED_TARGET_PLAN_TESTS_PASS")


if __name__=="__main__":test()
