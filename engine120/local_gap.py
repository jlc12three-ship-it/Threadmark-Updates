"""Research: timed, two-view native recovery of uncovered activity.

No word is removed or re-timed. A second distinct local crop must corroborate
each proposed new reading; the final audit continues to expose unresolved gaps.
This policy is not yet qualified to replace the released full-window verifier.
"""
from difflib import SequenceMatcher
import math

def lexical_word(w):
    from rapid_backend import lexical
    tokens=lexical(w["text"])
    return tokens[0] if len(tokens)==1 else None

def midpoint(w):return (w["start"]+w["end"])*.5

def propose(existing, first, second, gap, activity):
    """Individual, monotonic matches supported by two native contexts."""
    a,b=gap
    def allowed(w):
        x,y=w["start"],w["end"]
        return (lexical_word(w) and .06<=y-x<=1.6 and a-.10<=x<=y<=b+.10
                and w.get("probability",0)>=.64
                and sum(max(0,min(y,v)-max(x,u)) for u,v in activity)>=.55*(y-x)
                and all(min(y,t["end"])-max(x,t["start"])<=.03
                        and not (lexical_word(t)==lexical_word(w) and abs(midpoint(t)-midpoint(w))<.4)
                        for t in existing))
    primary=[w for w in first if allowed(w)]
    rival=[w for w in second if allowed(w)]
    proposals=[]
    for w in primary:
        matched=[z for z in rival if lexical_word(w)==lexical_word(z)
                 and abs(midpoint(w)-midpoint(z))<=.22
                 and min(w["end"],z["end"])-max(w["start"],z["start"])>=.30*max(w["end"]-w["start"],z["end"]-z["start"])]
        if len(matched)!=1:continue
        if sum(lexical_word(t)==lexical_word(w) and abs(midpoint(t)-midpoint(matched[0]))<=.22 for t in primary)!=1:continue
        if any(min(w["end"],t["end"])-max(w["start"],t["start"])>.03 for t in proposals):continue
        proposals.append(dict(w,text=" "+w["text"].strip(),check_text=True))
    return proposals

def recover(model,audio,start,stop,words,live,gaps):
    from rapid_backend import AlignmentError,RATE
    # Retain hard limits; unresolved gaps remain in the ordinary final audit.
    stats=model.local_stats
    for a,b in gaps[:3]:
        if not 1.9<=b-a<=9:continue
        lo=max(start,a-1.2);hi=min(stop,b+1.2)
        lo2=max(start,a-2.5);hi2=min(stop,b+2.5)
        if (hi2-lo2)-(hi-lo)<.55 or hi2-lo2>15:continue
        stats["tries"]+=1
        try:
            first=model._shift(model._read(audio[round(lo*RATE):round(hi*RATE)]),round(lo*RATE)/RATE)
            # No reason to spend the corroborating pass if the first read
            # supplies no plausible new lexical word in the vacancy.
            possible=[x for x in first if lexical_word(x) and a-.1<=x["start"]<=x["end"]<=b+.1 and x["probability"]>=.64]
            if not possible:continue
            second=model._shift(model._read(audio[round(lo2*RATE):round(hi2*RATE)]),round(lo2*RATE)/RATE)
        except (AlignmentError,RuntimeError,ValueError,MemoryError,OSError):continue
        add=propose(words,first,second,(a,b),live)
        if not add:continue
        stats["accepted"]+=len(add)
        words=sorted(words+add,key=lambda w:(w["start"],w["end"]))
    return words
