"""Overlap-only, word-conserving local fusion. The ordinary transcript is
immutable outside selected recovery cores. All new words must derive from
actual acoustic reads. No reference labels or user corrections enter fusion.
"""
from collections import defaultdict
from lattice import key,mid,width,word_support,intersection
def overlap(w,turns):
    s=word_support(w,turns);who=w.get("speaker")
    return who is not None and s.get(who,0.)>=.58 and any(k!=who and v>=.18 for k,v in s.items())
def same_time(a,b,limit=.42):
    return abs(mid(a)-mid(b))<=limit
def conflict(a,b):
    return abs(mid(a)-mid(b))<=.11 or intersection(a,b)/max(.05,min(width(a),width(b)))>=.5
def direct_echo(q,observations):
    # Two target masks may decode the same dominant utterance. Treat near
    # identical readings as echo risk, not proof of two simultaneous people.
    return any(z.get("speaker")!=q.get("speaker") and key(z)==key(q) and same_time(z,q,.25) for z in observations)
def local_merge(base,reads,turns,cores,substitutions=False):
    """Return hypothesis and alternatives, preserve all out-of-core words.
    Existing resolved speaker labels do not change. Additions and optional
    substitutions need local timed independent evidence.
    """
    out=[dict(w) for w in base];original=[dict(w) for w in base]
    alternatives=[];stats=defaultdict(int)
    def in_core(w):return any(a<=mid(w)<b for a,b in cores)
    c=[dict(w) for w in reads if key(w) and .035<=width(w)<=1.6 and in_core(w) and overlap(w,turns)]
    # Unique one-to-one native lexical-time observations. Reserve existing
    # words with existing speaker evidence before considering additions.
    pairs=[]
    for j,w in enumerate(c):
        for i,p in enumerate(out):
            if not in_core(p) or key(p)!=key(w) or not same_time(p,w):continue
            if p.get("speaker") not in (None,w.get("speaker")):continue
            pairs.append((abs(mid(p)-mid(w)),i,j))
    usedp=set();usedc=set();corroborated=defaultdict(list)
    for _,i,j in sorted(pairs):
        if i in usedp or j in usedc:continue
        p=out[i];w=c[j]
        if direct_echo(w,c):
            alternatives.append(dict(word=w,reason="competing same lexical read on other speaker"));continue
        usedp.add(i);usedc.add(j);who=w["speaker"]
        if p.get("speaker") is None and word_support(p,turns).get(who,0.)>=.60:
            p["speaker"]=who;stats["resolvedLocalIdentity"]+=1
        corroborated[who].append((mid(w),i,j));stats["corroborated"]+=1
    def neighbor_anchors(w):
        t=mid(w);return [q for q in corroborated[w["speaker"]] if abs(q[0]-t)<=1.25]
    for j,w in sorted(enumerate(c),key=lambda x:(x[1]["start"],x[0])):
        if j in usedc:continue
        who=w["speaker"]
        # Strongly avoid duplicate lexical output even cross-speaker where
        # overlap evidence is otherwise ambiguous.
        if direct_echo(w,c) or any(key(p)==key(w) and same_time(p,w,.48) for p in out):
            alternatives.append(dict(word=w,reason="duplicate or acoustic echo"));continue
        peers=[(i,p) for i,p in enumerate(out) if in_core(p) and p.get("speaker") in (None,who) and conflict(p,w)]
        other=[p for p in out if p.get("speaker") not in (None,who) and intersection(p,w)>.025]
        anchors=neighbor_anchors(w)
        if peers:
            # Optional correction only when same hypothetical voice is
            # supported by exact lexical anchors either side. Do not replace
            # original unclear or confirmed words; native alternatives stored.
            if substitutions and len(peers)==1:
                i,p=peers[0];t=mid(w)
                left=any(a<t-.06 for a,_,__ in anchors);right=any(a>t+.06 for a,_,__ in anchors)
                if i not in usedp and p.get("speaker")==who and other and left and right and abs(mid(p)-t)<=.22:
                    alternatives.append(dict(original=p,corrected=w,reason="local same-voice anchored substitution"))
                    out[i]=w;usedp.add(i);usedc.add(j);stats["substituted"]+=1;continue
            alternatives.append(dict(word=w,reason="same voice or unresolved primary word competes"));continue
        if not other:
            alternatives.append(dict(word=w,reason="no distinct simultaneous lexical voice"));continue
        # Local target activity plus distinct speaker word independently
        # recovered in the original transcript. A neighbor gives additional
        # identity evidence; stronger activity can support a short isolated
        # acknowledgement otherwise.
        if not anchors and word_support(w,turns).get(who,0.)<.85:
            alternatives.append(dict(word=w,reason="insufficient short utterance anchor"));continue
        out.append(w);usedc.add(j);stats["added"]+=1
    # No changes whatsoever outside the localized recovery cores. Every
    # resolved label which was known in original is preserved for that word.
    assert [w for w in original if not in_core(w)]==[w for w in out if not in_core(w)]
    if not substitutions:assert len(out)>=len(original)
    return sorted(out,key=lambda w:(w["start"],w["end"],-1 if w.get("speaker") is None else w["speaker"])),alternatives,dict(stats)
def test():
    turns=[dict(start=0.,end=4.,speaker=0),dict(start=1.,end=2.,speaker=1)]
    base=[dict(text="outside",start=.1,end=.4,speaker=0),dict(text="hello",start=1.2,end=1.6,speaker=0)]
    extra=[dict(text="yeah",start=1.3,end=1.5,speaker=1)]
    q,a,s=local_merge(base,extra,turns,[(1.,2.)])
    assert len(q)==3 and q[0]==base[0] and s["added"]==1
    same=[dict(text="hello",start=1.2,end=1.6,speaker=1)]
    assert len(local_merge(base,same,turns,[(1.,2.)])[0])==2
    uncertain=[dict(text="hello",start=1.2,end=1.6,speaker=None)]
    assert len(local_merge(uncertain,extra,turns,[(1.,2.)])[0])==1
    resolved,_,s=local_merge(uncertain,[dict(text="hello",start=1.2,end=1.6,speaker=0)],turns,[(1.,2.)])
    assert resolved[0]["speaker"]==0
    print("LOCAL_OVERLAP_FUSION_TESTS_PASS",flush=True)
if __name__=="__main__":test()
