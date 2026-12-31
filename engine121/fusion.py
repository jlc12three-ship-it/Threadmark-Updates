"""Conservative word-conserving fusion. Never delete draft words.
Use diarizer support and native times; unconfirmed words stay unclear.
No human reference labels, no synthetic confidence scores.
"""
from collections import defaultdict
from scoring import tokens
def intersects(a,b,c,d):return max(0.,min(b,d)-max(a,c))
def support(word,turns):
    a,b=word["start"],word["end"]
    if b<=a:return {}
    by=defaultdict(list)
    for t in turns:
        left=max(a,t["start"]);right=min(b,t["end"])
        if right>left:by[t["speaker"]].append((left,right))
    out={}
    for k,spans in by.items():
        joined=[]
        for l,r in sorted(spans):
            if joined and l<=joined[-1][1]:joined[-1]=(joined[-1][0],max(r,joined[-1][1]))
            else:joined.append((l,r))
        out[k]=sum(r-l for l,r in joined)/(b-a)
    return out
def speaker(word,turns):
    by=support(word,turns)
    ordered=sorted(by.items(),key=lambda kv:(-kv[1],kv[0]))
    if not ordered or ordered[0][1]<.6:return None
    if len(ordered)>1 and ordered[0][1]-ordered[1][1]<.35:return None
    return ordered[0][0]
def _mid(w):return (w["start"]+w["end"])/2
def merge(draft,conditioned,turns):
    primary=[dict(w,speaker=speaker(w,turns)) for w in draft]
    # One-to-one lexical onset agreement. Never reuse a corroborator for
    # repetitions. Strengthen speaker attribution only if native turn agrees.
    pairs=[]
    for j,c in enumerate(conditioned):
        lex=tokens(c["text"])
        if not lex:continue
        for i,p in enumerate(primary):
            if tokens(p["text"])==lex and abs(_mid(p)-_mid(c))<=.5:
                pairs.append((abs(_mid(p)-_mid(c)),i,j))
    usedp=set();usedc=set();attribution=0
    for _,i,j in sorted(pairs):
        if i in usedp or j in usedc:continue
        p=primary[i];c=conditioned[j];by=support(c,turns);who=c["speaker"]
        usedp.add(i);usedc.add(j)
        if by.get(who,0)>=.55 and (p["speaker"] is None or p["speaker"]==who):
            if p["speaker"] is None:attribution+=1
            p["speaker"]=who
    additions=[]
    for j,c in enumerate(conditioned):
        if j in usedc:continue
        lex=tokens(c["text"]);a,b=c["start"],c["end"]
        if not lex or not .045<=b-a<=1.8:continue
        by=support(c,turns);who=c["speaker"]
        if by.get(who,0)<.65 or not any(k!=who and v>=.22 for k,v in by.items()):continue
        # Suppress uncertain repetitions only as candidate additions, never
        # remove a draft word. Require disjoint lexical evidence or a clearly
        # simultaneous other speaker rather than re-reading one speaker twice.
        if any(tokens(p["text"])==lex and abs(_mid(p)-_mid(c))<=.7 for p in primary+additions):continue
        if any(p["speaker"]==who and intersects(a,b,p["start"],p["end"])>.04 for p in primary+additions):continue
        additions.append(dict(c))
    merged=sorted(primary+additions,key=lambda w:(w["start"],-1 if w["speaker"] is None else w["speaker"]))
    assert sum(len(tokens(w["text"])) for w in merged)>=sum(len(tokens(w["text"])) for w in draft)
    return merged,dict(corroborated=len(usedc),attributionResolved=attribution,added=len(additions),candidateWords=len(conditioned))
def doc(words,turns):
    return dict(segments=[dict(start=w["start"],end=w["end"],text=w["text"],speaker="Unclear speaker" if w["speaker"] is None else f"Speaker {w['speaker']+1}",
                               words=[{k:w[k] for k in ("text","start","end")}]) for w in words],evidence={})
if __name__=="__main__":
    turns=[dict(start=0,end=2,speaker=0),dict(start=.5,end=1.2,speaker=1)]
    draft=[dict(text="yes",start=.6,end=.9)]
    cond=[dict(text="yes",start=.6,end=.9,speaker=0),dict(text="okay",start=.7,end=1.,speaker=1)]
    out,stats=merge(draft,cond,turns)
    assert len(out)==2 and stats["added"]==1 and stats["attributionResolved"]==1
    # Candidate repetition cannot remove or duplicate pre-existing words.
    out,stats=merge(draft,[cond[0],cond[0]],turns)
    assert len(out)==1
    print("PASS primary word conservation, anonymous attribution and overlap additions")
