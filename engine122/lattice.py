"""Acoustic word lattice for speaker-aware draft/conditioned fusion.
No human references; every selectable word has a native observation.
Unselected acoustic alternatives remain available for review.
"""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"engine120"),str(ROOT/"engine121")]
from collections import defaultdict
from bisect import bisect_left,bisect_right
from fusion import support,speaker
from scoring import tokens
def key(w):return tuple(tokens(w["text"]))
def mid(w):return (w["start"]+w["end"])/2
def width(w):return max(0.,w["end"]-w["start"])
def intersection(a,b):return max(0.,min(a["end"],b["end"])-max(a["start"],b["start"]))
def word_support(w,turns):
    if width(w)>0:return support(w,turns)
    # Native instantaneous word: use point evidence only, keep original timing.
    return {t["speaker"]:1. for t in turns if t["start"]<=w["start"]<t["end"]}
def clear_speaker(w,turns):
    s=word_support(w,turns);r=sorted(s.items(),key=lambda z:(-z[1],z[0]))
    if not r or r[0][1]<.60:return None
    if len(r)>1 and r[0][1]-r[1][1]<.35:return None
    return r[0][0]
def match(draft,cond,turns,delta=.48):
    """Mutual lexical evidence, one-to-one, ordered nearest acoustic pairs.
    Do not merge simultaneous repeated words from different speakers.
    """
    ix=defaultdict(list)
    for i,w in enumerate(draft):
        if key(w):ix[key(w)].append((mid(w),i))
    for k in ix:ix[k].sort()
    pairs=[]
    for j,c in enumerate(cond):
        k=key(c);x=mid(c)
        if not k:continue
        rows=ix[k]
        for _,i in rows[bisect_left(rows,(x-delta,-1)):bisect_right(rows,(x+delta,float("inf")))]:
            p=draft[i];who=clear_speaker(p,turns);s=word_support(p,turns)
            if who is not None and who!=c["speaker"]:continue
            if s.get(c["speaker"],0)<.35 and word_support(c,turns).get(c["speaker"],0)<.60:continue
            pairs.append((abs(x-mid(p)),abs(c["start"]-p["start"]),i,j))
    a={};b={}
    for _,__,i,j in sorted(pairs):
        if i in a or j in b:continue
        a[i]=j;b[j]=i
    return a,b
def lattice(draft,conditioned,turns,exclusive_additions=False):
    if not any(key(w) for w in draft):raise ValueError("empty acoustic draft; refuse to fuse")
    if not any(key(w) for w in conditioned):raise ValueError("empty conditioned stream; refuse to fuse")
    d=sorted(draft,key=lambda w:(w["start"],w["end"]))
    c=sorted(conditioned,key=lambda w:(w["start"],w["speaker"]))
    a,b=match(d,c,turns)
    words=[];attributed=0;alternatives=[]
    for i,w in enumerate(d):
        who=clear_speaker(w,turns)
        if i in a:
            other=c[a[i]]
            if (who is None or who==other["speaker"]) and (word_support(w,turns).get(other["speaker"],0)>=.35 or word_support(other,turns).get(other["speaker"],0)>=.65):
                if who is None:attributed+=1
                who=other["speaker"]
        words.append(dict(w,speaker=who))
    added_overlap=0;added_exclusive=0
    # Index spoken words by onset; process unmatched second-view evidence.
    for j,w in enumerate(c):
        if j in b or not key(w) or not .045<=width(w)<=1.8:continue
        s=word_support(w,turns);who=w["speaker"]
        if s.get(who,0)<.65:
            alternatives.append(dict(word=w,why="weak native activity"));continue
        overlapping=any(k!=who and v>=.20 for k,v in s.items())
        # A same-lexical observation can be a second person speaking
        # simultaneously only when both are independently identified.
        near=[p for p in words if abs(mid(p)-mid(w))<=.85]
        similar=[p for p in near if key(p)==key(w) and abs(mid(p)-mid(w))<=.65]
        if similar and any(p["speaker"] is None or p["speaker"]==who or not overlapping or intersection(p,w)<.04 for p in similar):
            alternatives.append(dict(word=w,why="potential repeat"));continue
        same=[p for p in near if p["speaker"] in (who,None) and intersection(p,w)>.035]
        if same:
            alternatives.append(dict(word=w,why="competing acoustic read"));continue
        if overlapping:
            # Another identified voice must already be present locally.
            if not any(p["speaker"] not in (who,None) and intersection(p,w)>.025 for p in near):
                alternatives.append(dict(word=w,why="uncorroborated overlap"));continue
            words.append(dict(w));added_overlap+=1
        elif exclusive_additions:
            # A gap bracketed by two independently matched lexical anchors
            # of the same voice; don't introduce words across a turn boundary.
            prior=[k for k in b if c[k]["speaker"]==who and c[k]["end"]<=w["start"] and 0<=w["start"]-c[k]["end"]<=1.0]
            after=[k for k in b if c[k]["speaker"]==who and c[k]["start"]>=w["end"] and 0<=c[k]["start"]-w["end"]<=1.0]
            if not prior or not after:
                alternatives.append(dict(word=w,why="unbracketed exclusive read"));continue
            left=d[b[max(prior)]];right=d[b[min(after)]]
            if left["end"]>w["start"]+.06 or right["start"]<w["end"]-.06:
                alternatives.append(dict(word=w,why="anchor timing conflict"));continue
            if any(p["speaker"] not in (who,None) and intersection(p,w)>.03 for p in near):
                alternatives.append(dict(word=w,why="speaker conflict"));continue
            words.append(dict(w));added_exclusive+=1
        else:alternatives.append(dict(word=w,why="exclusive alternative"))
    # Every original draft lexical token is present; alternative acoustic
    # readings can be retained for optional correction/review.
    assert sum(len(key(w)) for w in words)>=sum(len(key(w)) for w in draft)
    words.sort(key=lambda w:(w["start"],-1 if w["speaker"] is None else w["speaker"],w["end"]))
    return words,alternatives,dict(matched=len(a),attributionResolved=attributed,addedOverlap=added_overlap,addedExclusive=added_exclusive,alternatives=len(alternatives))
if __name__=="__main__":
    def w(a,b,text,s=None):return dict(start=a,end=b,text=text,speaker=s)
    draft=[w(0,.2,"hello"),w(.4,.6,"yes"),w(.8,1.,"there")]
    cond=[w(0,.2,"hello",0),w(.4,.6,"yes",0),w(.48,.68,"okay",1),w(.8,1.,"there",0)]
    turns=[w(0,1.1,"",0),w(.42,.72,"",1)]
    out,alt,st=lattice(draft,cond,turns)
    assert st["addedOverlap"]==1 and len(out)==4 and any(x["text"]=="okay" and x["speaker"]==1 for x in out)
    out,alt,st=lattice(draft,[cond[0],cond[1],cond[1],cond[3]],turns)
    assert len(out)==3
    d=[w(0,.2,"hello"),w(.8,1.,"there")]
    c=[w(0,.2,"hello",0),w(.4,.6,"friend",0),w(.8,1.,"there",0)]
    out,alt,st=lattice(d,c,[w(0,1.1,"",0)],True)
    assert st["addedExclusive"]==1 and [x["text"] for x in out]==["hello","friend","there"]
    out,alt,st=lattice(d,c,[w(0,1.1,"",0)],False)
    assert st["addedExclusive"]==0 and len(alt)==1
    print("PASS lattice speaker support, original-word conservation, repeat and bracketing checks")
