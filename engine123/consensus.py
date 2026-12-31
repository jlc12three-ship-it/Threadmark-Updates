"""Time-constrained acoustic agreement, not text rewriting.
A draft/independent ASR pair can be reconciled by actual conditioned words.
All selectable words retain an observed timestamp and original alternatives.
No reference enters any inference or selection function.
"""
from pathlib import Path
import sys,math
from collections import defaultdict
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/p) for p in ("engine123","engine122","engine121","engine120")]
from lattice import key,mid,width,intersection,word_support,clear_speaker
from speaker_path import assign
from scoring import reference_rows,overlapping
import numpy as np
def same_voice(a,b):
    return a.get("speaker") is None or b.get("speaker") is None or a["speaker"]==b["speaker"]
def align(a,b):
    """Monotone time-constrained edit alignment. More expensive than
    greedy matching but bounded to the native 180s research viewport."""
    n,m=len(a),len(b)
    if n*m>4_000_000:raise ValueError("alignment viewport too large")
    trace=np.zeros((n+1,m+1),dtype=np.uint8);trace[0,1:]=2;trace[1:,0]=1
    previous=[float(x) for x in range(m+1)]
    ak=[key(w) for w in a];bk=[key(w) for w in b]
    at=[mid(w) for w in a];bt=[mid(w) for w in b]
    asp=[w.get("speaker") for w in a];bsp=[w.get("speaker") for w in b]
    for i in range(1,n+1):
        current=[float(i)]+[0.]*m
        for j in range(1,m+1):
            up=previous[j]+1.;left=current[j-1]+1.
            cost,route=(up,1) if up<=left else (left,2)
            delta=abs(at[i-1]-bt[j-1])
            voices=asp[i-1] is None or bsp[j-1] is None or asp[i-1]==bsp[j-1]
            equal=bool(ak[i-1] and ak[i-1]==bk[j-1])
            if voices and ((equal and delta<=.75) or (delta<=.34 and bool(ak[i-1]) and bool(bk[j-1]))):
                diagonal=previous[j-1]+(.22*delta if equal else 1.20+.45*delta)
                if diagonal<=cost:cost,route=diagonal,3
            current[j]=cost;trace[i,j]=route
        previous=current
    pairs=[];i=n;j=m
    while i or j:
        t=int(trace[i,j])
        if t==3:pairs.append((i-1,j-1));i-=1;j-=1
        elif t==1:pairs.append((i-1,None));i-=1
        else:pairs.append((None,j-1));j-=1
    return list(reversed(pairs))
def native_confirm(w,cond,turns,delta=.48):
    if not key(w):return None
    chosen=[]
    for c in cond:
        if key(c)!=key(w) or abs(mid(c)-mid(w))>delta or not same_voice(w,c):continue
        who=c.get("speaker")
        if who is None or max(word_support(w,turns).get(who,0.),word_support(c,turns).get(who,0.))<.50:continue
        chosen.append(c)
    if len(chosen)!=1:return None
    return chosen[0]
def exclusive(w,who,turns):
    s=word_support(w,turns)
    return who is not None and s.get(who,0.)>=.65 and not any(k!=who and v>=.18 for k,v in s.items())
def actual_confidence(w):
    v=w.get("minLogprob")
    return v if isinstance(v,(int,float)) and math.isfinite(v) else None
def duplicate(w,out,delta=.45):
    return any(key(p)==key(w) and abs(mid(p)-mid(w))<=delta and same_voice(w,p) for p in out if key(p))
def competing(w,out,strict=False):
    for p in out:
        if not key(p) or not same_voice(w,p):continue
        denom=max(.04,min(width(w),width(p)))
        if abs(mid(w)-mid(p))<=.12 or intersection(w,p)/denom >=(.50 if strict else .66):return True
    return False
def residual_recovery(words,conditioned,turns):
    """Experimental extra condition-only speech in actual overlap.
    No same-speaker timed competitor; native speaker support required.
    Unselected readings remain alternatives, no existing word deleted.
    """
    out=list(words);added=0;alternatives=[]
    c=sorted(conditioned,key=lambda w:w["start"])
    for w in c:
        if not key(w) or not .035<=width(w)<=1.6 or duplicate(w,out):continue
        who=w.get("speaker");s=word_support(w,turns)
        if s.get(who,0.)<.65 or not any(k!=who and v>=.20 for k,v in s.items()):continue
        # Distinguish poorly assigned primary tokens from a distinct,
        # already anchored voice. Never add on top of a likely reading
        # of the same voice at the same time.
        if competing(w,out):alternatives.append(dict(word=w,reason="competing word"));continue
        local=[p for p in out if abs(mid(p)-mid(w))<=1.]
        neighbor=any(p.get("speaker")==who and abs(mid(p)-mid(w))<=.8 for p in local)
        if not neighbor:
            # Uncorroborated isolated voice requires a distinct active
            # identity with native support and actual concurrent speech.
            neighbor=any(p.get("speaker") not in (None,who) and intersection(p,w)>.03 for p in local)
        if not neighbor:alternatives.append(dict(word=w,reason="weak local corroboration"));continue
        out.append(dict(w));added+=1
    assert sum(len(key(w)) for w in out)>=sum(len(key(w)) for w in words)
    return sorted(out,key=lambda w:(w["start"],w["end"])),alternatives,added
def reconcile(primary,independent,conditioned,turns,mode="confirmed"):
    if mode not in ("confirmed","residual","confidence"):raise ValueError("unknown mode")
    pa,_=assign(primary,turns,conditioned)
    pb,_=assign(independent,turns,conditioned)
    pairs=align(pa,pb);out=[];pending=[];alt=[];stats=dict(equal=0,replaced=0,added=0,confidenceReplaced=0,confidenceAdded=0,residualAdded=0)
    for i,j in pairs:
        a=pa[i] if i is not None else None;b=pb[j] if j is not None else None
        if a is not None and b is not None and key(a)==key(b):
            stats["equal"]+=bool(key(a));out.append(a);continue
        cb=native_confirm(b,conditioned,turns) if b is not None else None
        ca=native_confirm(a,conditioned,turns) if a is not None else None
        if a is not None and b is not None and key(a) and key(b):
            who=cb["speaker"] if cb is not None else b.get("speaker")
            # Do not mistake simultaneous utterances for substitutions.
            compatible=(a.get("speaker")==who and who is not None) or (
                exclusive(a,who,turns) and exclusive(b,who,turns))
            confirmed=cb is not None and ca is None and compatible
            conf=actual_confidence(b)
            experimental=mode=="confidence" and ca is None and compatible and conf is not None and conf>=-.18 and exclusive(a,who,turns) and exclusive(b,who,turns)
            if (confirmed or experimental) and len(key(b))>=len(key(a)):
                z=dict(b,speaker=who);out.append(z);alt.append(dict(original=a,corrected=z))
                stats["replaced" if confirmed else "confidenceReplaced"]+=1
                continue
        if a is not None:out.append(a)
        if b is not None and key(b):
            who=cb["speaker"] if cb is not None else b.get("speaker")
            if cb is not None:pending.append((dict(b,speaker=who),False))
            elif mode=="confidence" and actual_confidence(b) is not None and actual_confidence(b)>=-.12 and exclusive(b,who,turns):
                pending.append((dict(b,speaker=who),True))
    for w,confidence_only in pending:
        if duplicate(w,out) or competing(w,out,strict=True):continue
        out.append(w);stats["confidenceAdded" if confidence_only else "added"]+=1
    if mode in ("residual","confidence"):
        out,other,n=residual_recovery(out,conditioned,turns);alt.extend(other);stats["residualAdded"]=n
    out,path=assign(out,turns,conditioned)
    # Every substitution retains its alternative, no standalone deletion.
    assert sum(len(key(w)) for w in out)>=sum(len(key(w)) for w in primary)
    return out,alt,stats|dict(path=path,alternatives=len(alt))
def optimistic_coverage(reference,views,tolerance=.6):
    """Evaluation ONLY: optimistic lexical/time match count, not WER
    or a realizable transcript. Union may double-count a repeated acoustic
    observation; don't use this diagnostic as a qualification metric."""
    r=reference_rows(reference);o=overlapping(r)
    ref_by=defaultdict(list);hyp_by=defaultdict(list)
    for i,(t,a,b,s) in enumerate(r):ref_by[t].append((a,i))
    for view in views:
        for w in view:
            for t in key(w):hyp_by[t].append(w["start"])
    matched=set()
    for lex,rows in ref_by.items():
        rs=sorted(rows);hs=sorted(hyp_by[lex]);i=j=0
        while i<len(rs) and j<len(hs):
            t,index=rs[i];u=hs[j]
            if u<t-tolerance:j+=1
            elif t<u-tolerance:i+=1
            else:matched.add(index);i+=1;j+=1
    return dict(reference=len(r),matched=len(matched),missing=len(r)-len(matched),
       overlapRef=sum(o),overlapMatched=sum(o[i] for i in matched),
       exclusiveRef=len(r)-sum(o),exclusiveMatched=sum(not o[i] for i in matched))
if __name__=="__main__":
    def w(a,b,t,s=0):return dict(start=a,end=b,text=t,speaker=s)
    a=[w(0,.2,"I"),w(.3,.5,"know"),w(.6,.8,"it")]
    b=[w(0,.2,"I"),w(.3,.5,"own"),w(.6,.8,"it")]
    turns=[w(0,1,"",0)];c=[w(.3,.5,"own")]
    out,alt,s=reconcile(a,b,c,turns)
    assert [x["text"] for x in out]==["I","own","it"] and s["replaced"]==1 and len(alt)==1
    out,alt,s=reconcile(a,b,[],turns)
    assert [x["text"] for x in out]==["I","know","it"]
    out,alt,s=reconcile(a,b,c,[w(0,1,"",0),w(.3,.5,"",1)])
    assert len(out)>=3
    result=optimistic_coverage([(0,.2,"I","A"),(.3,.5,"own","A")],[a,b])
    assert result["matched"]==2
    print("PASS timed acoustic agreement and no pure deletions; optimistic diagnostic separate")
