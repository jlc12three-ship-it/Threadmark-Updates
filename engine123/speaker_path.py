"""Time-aware anonymous speaker assignment from native activity and acoustic
word anchors. Scores are heuristic margins, not calibrated probabilities.
Never changes lexical content or native timestamps; do not force uncertainty.
"""
from pathlib import Path
import sys,math
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/"engine120"),str(ROOT/"engine121"),str(ROOT/"engine122"),str(ROOT/"engine123")]
from lattice import key,word_support,match
def assign(words,turns,conditioned):
    p=sorted(words,key=lambda w:(w["start"],w["end"]));c=sorted(conditioned,key=lambda w:w["start"])
    ids=sorted({t["speaker"] for t in turns});states=[None]+ids
    if not p:return [],dict(assigned=0,unclear=0,changed=0,anchored=0)
    if not ids:return [dict(w,speaker=None) for w in p],dict(assigned=0,unclear=len(p),changed=0,anchored=0)
    anchors,_=match(p,c,turns)
    emissions=[];evidence=[];fixed={}
    for i,w in enumerate(p):
        s=word_support(w,turns)
        # Surrounding native activity is contextual support, not a change
        # to the word clock. Nearby speakers cannot become a hard anchor.
        context=word_support(dict(start=max(0,w["start"]-.16),end=w["end"]+.16),turns)
        ordered=sorted(s.values(),reverse=True);top=ordered[0] if ordered else 0.
        ambig=len(ordered)>1 and ordered[1]>=.3 and top-ordered[1]<.35
        unknown=1.55 if ambig else .95 if top<.35 else .20
        row={None:unknown};allowed={None}
        if i in anchors:
            q=c[anchors[i]];who=q["speaker"]
            if s.get(who,0)>=.30 or word_support(q,turns).get(who,0)>=.60:fixed[i]=who
        for k in ids:
            native=s.get(k,0.);near=context.get(k,0.)
            if native<.12 and near<.48 and fixed.get(i)!=k:
                row[k]=-1e6;continue
            allowed.add(k)
            row[k]=3.0*native+.65*near+(3.8 if fixed.get(i)==k else 0.)
            # If both voices are active, never force a label on two
            # equally plausible simultaneous lexical readings.
            if ambig and i not in fixed:row[k]-=.75
        if i in fixed:
            # No smoothing over a corroborated short interruption.
            for k in states:
                if k!=fixed[i]:row[k]-=2.
        emissions.append(row);evidence.append(allowed)
    def transition(i,a,b):
        if a==b:return 0.
        if a is None or b is None:return -.08
        gap=max(0.,p[i]["start"]-p[i-1]["end"])
        if gap>=.55:return 0.
        if emissions[i][b]-emissions[i].get(a,-1e6)>=2.:return 0.
        return -.32*(1-gap/.55)
    forward=[dict(emissions[0])];backp=[]
    for i in range(1,len(p)):
        curr={};prev={}
        for b in states:
            a=max(states,key=lambda a:forward[i-1][a]+transition(i,a,b))
            curr[b]=forward[i-1][a]+transition(i,a,b)+emissions[i][b];prev[b]=a
        forward.append(curr);backp.append(prev)
    backward=[{} for _ in p];backward[-1]={k:0. for k in states}
    for i in range(len(p)-2,-1,-1):
        backward[i]={a:max(transition(i+1,a,b)+emissions[i+1][b]+backward[i+1][b] for b in states) for a in states}
    path=[max(states,key=lambda k:forward[-1][k])]
    for j in range(len(backp)-1,-1,-1):path.append(backp[j][path[-1]])
    path.reverse();out=[];margins=[]
    for i,(w,who) in enumerate(zip(p,path)):
        val=forward[i][who]+backward[i][who]
        other=max((forward[i][k]+backward[i][k] for k in states if k!=who),default=-1e6)
        margin=val-other;margins.append(margin)
        # A locally ambiguous path remains unclear unless there is a real
        # matched native speaker-conditioned lexical observation.
        if who not in evidence[i] or (who is not None and margin<.24 and fixed.get(i)!=who):who=None
        out.append(dict(w,speaker=who))
    assert [w["text"] for w in p]==[w["text"] for w in out]
    assert [(w["start"],w["end"]) for w in p]==[(w["start"],w["end"]) for w in out]
    return out,dict(assigned=sum(w["speaker"] is not None for w in out),unclear=sum(w["speaker"] is None for w in out),
        changed=sum(w.get("speaker")!=z["speaker"] for w,z in zip(p,out)),anchored=len(fixed),
        meanMargin=round(sum(margins)/len(margins),3))
if __name__=="__main__":
    def w(a,b,t,s=None):return dict(start=a,end=b,text=t,speaker=s)
    words=[w(0,.2,"hello"),w(.3,.5,"yes"),w(.55,.8,"there")]
    turns=[w(0,1,"",0),w(.28,.52,"",1)]
    cond=[w(.3,.5,"yes",1)]
    result,stats=assign(words,turns,cond)
    assert [x["speaker"] for x in result]==[0,1,0]
    result,stats=assign([w(2,2.1,"unknown")],turns,[])
    assert result[0]["speaker"] is None
    print("PASS strong interruption anchor, no speaker hallucination, word/time conservation")
