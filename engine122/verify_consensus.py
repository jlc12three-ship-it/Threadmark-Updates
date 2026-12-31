"""Bounded three-view acoustic verification, never an LLM rewrite.
Primary: speaker-conditioned native words. Draft: independent unconditioned
recognition of same waveform (related weights). Verifier: separate Zipformer
architecture, only for short conflicting spans. No reference input.
"""
import re
from collections import defaultdict
def lex(s):return tuple(re.findall(r"[^\W_]+",s.casefold()))
def onset(w):return float(w["start"])
def duration(z):return max(0.,z["end"]-z["start"])
def span_overlap(a,b,c,d):return max(0.,min(b,d)-max(a,c))
def coverage(a,b,turns,speaker):
    spans=sorted((max(a,t["start"]),min(b,t["end"])) for t in turns
        if t["speaker"]==speaker and span_overlap(a,b,t["start"],t["end"])>0)
    merged=[]
    for l,r in spans:
        if merged and l<=merged[-1][1]:merged[-1]=(merged[-1][0],max(r,merged[-1][1]))
        else:merged.append((l,r))
    return sum(r-l for l,r in merged)/max(.001,b-a)
def eligible(a,b,who,turns):
    # Exclude an interruption even if it occupies only a small fraction.
    return coverage(a,b,turns,who)>=.78 and not any(t["speaker"]!=who and
            span_overlap(a,b,t["start"],t["end"])>=.05 for t in turns)
def anchors(primary,draft,turns,tolerance=.45):
    pa=defaultdict(list);da=defaultdict(list)
    for i,w in enumerate(primary):pa[lex(w["text"])].append(i)
    for j,w in enumerate(draft):da[lex(w["text"])].append(j)
    pairs=[]
    for key,indices in pa.items():
        if not key:continue
        for i in indices:
            x=primary[i]
            if x.get("speaker") is None or duration(x)<=0:continue
            near=[j for j in da[key] if abs(onset(x)-onset(draft[j]))<=tolerance]
            if len(near)!=1:continue
            j=near[0];y=draft[j]
            if duration(y)<=0 or sum(abs(onset(primary[k])-onset(y))<=tolerance for k in indices)!=1:continue
            a=min(x["start"],y["start"]);b=max(x["end"],y["end"])
            if eligible(a,b,x["speaker"],turns):pairs.append((i,j))
    out=[];last=-1
    for i,j in sorted(pairs):
        if j>last:out.append((i,j));last=j
    return out
def plan(primary,draft,turns,length,budget=.15):
    if not 0<=budget<=.3:raise ValueError("verification budget out of bounds")
    p=sorted(primary,key=onset);d=sorted(draft,key=onset);matches=anchors(p,d,turns)
    proposals=[]
    for (i,j),(k,l) in zip(matches,matches[1:]):
        if k==i+1 and l==j+1:continue
        old=p[i+1:k];new=d[j+1:l];who=p[i]["speaker"]
        if not new or any(x["speaker"]!=who for x in p[i:k+1]):continue
        oldlex=tuple(z for w in old for z in lex(w["text"]))
        newlex=tuple(z for w in new for z in lex(w["text"]))
        # No pure deletion, no shorter rewrite, no meeting-wide language changes.
        if not newlex or oldlex==newlex or len(newlex)<len(oldlex) or len(newlex)>8:continue
        if len(old)>5 or len(new)>5:continue
        a=min(p[i]["start"],d[j]["start"]);b=max(p[k]["end"],d[l]["end"])
        if not .15<=b-a<=4.0 or not eligible(a,b,who,turns):continue
        if any(duration(w)<=0 or w["start"]<a or w["end"]>b for w in new):continue
        left=max(0.,a-.4);right=min(length,b+.4)
        if right<=left:continue
        proposals.append(dict(i=i+1,k=k,who=who,left=left,right=right,
            old=old,new=new,evidence=d[j:l+1],priority=(max(len(oldlex),len(newlex)))/(right-left)))
    chosen=[];spent=0.
    for q in sorted(proposals,key=lambda q:(-q["priority"],q["left"])):
        cost=q["right"]-q["left"]
        if spent+cost>budget*length+1e-8:continue
        if any(span_overlap(q["left"],q["right"],r["left"],r["right"])>0 for r in chosen):continue
        chosen.append(q);spent+=cost
    return p,sorted(chosen,key=lambda q:q["i"]),dict(proposed=len(proposals),selected=len(chosen),audioSeconds=round(spent,4))
def corroborated(evidence,readings,tolerance=.5):
    # Both bounding anchors and every candidate lexical word must occur in
    # the independent recognition results, in order and at actual native times.
    target=[(w["start"],z) for w in evidence for z in lex(w["text"])]
    result=[(t,z) for w,t in readings for z in lex(w)]
    n=len(target);matches=0
    for i in range(len(result)-n+1):
        q=result[i:i+n]
        if all(x[1]==y[1] and abs(x[0]-y[0])<=tolerance for x,y in zip(target,q)):matches+=1
    return matches==1
def verify(primary,draft,turns,length,read,budget=.15):
    p,plans,stats=plan(primary,draft,turns,length,budget)
    accepted=[];errors=0;alternatives=[]
    for q in plans:
        try:ok=corroborated(q["evidence"],read(q["left"],q["right"]))
        except Exception:errors+=1;continue
        if not ok:continue
        replacements=[dict(w,speaker=q["who"]) for w in q["new"]]
        accepted.append((q["i"],q["k"],replacements))
        alternatives.append(dict(start=q["left"],end=q["right"],speaker=q["who"],original=q["old"],corrected=replacements))
    out=list(p)
    for a,b,v in reversed(accepted):out[a:b]=v
    # No total lexical-word loss. All replacements must retain actual draft
    # timestamps and the original, acoustically supported anonymous identity.
    assert len([z for w in out for z in lex(w["text"])])>=len([z for w in p for z in lex(w["text"])])
    return sorted(out,key=onset),alternatives,stats|dict(accepted=len(accepted),verificationFailures=errors)
if __name__=="__main__":
    def w(t,s,x=0):return dict(start=t,end=t+.2,text=s,speaker=x)
    p=[w(1,"I"),w(1.3,"know"),w(1.6,"this")]
    d=[w(1,"I"),w(1.3,"own"),w(1.6,"this")]
    active=[dict(start=0,end=4,speaker=0)]
    reads=lambda a,b:[("I",1),("own",1.3),("this",1.6)]
    out,alt,s=verify(p,d,active,20,reads)
    assert [x["text"] for x in out]==["I","own","this"] and s["accepted"]==1 and alt[0]["original"][0]["text"]=="know"
    for turns,rd in [(active+[dict(start=1.3,end=1.5,speaker=1)],reads),(active,lambda a,b:[("I",1),("know",1.3),("this",1.6)]),(active,lambda a,b:[("I",1),("own",1.9),("this",2.4)])]:
        out,_,s=verify(p,d,turns,20,rd);assert out==p and not s["accepted"]
    out,_,s=verify(p,d,active,20,reads,budget=.001);assert out==p and s["audioSeconds"]==0
    print("PASS bounded corroboration, speaker overlap veto, timing veto, budget and original alternatives")
