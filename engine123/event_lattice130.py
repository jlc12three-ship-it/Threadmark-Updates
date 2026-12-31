"""Research-only overlap event lattice. Preserve base observations except
for constrained, independently corroborated local label/substitution changes.
Every lexical candidate is an actual acoustic word. No reference input.
"""
from pathlib import Path
import sys,json,time,tempfile
from collections import defaultdict,Counter
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/p) for p in ("engine123","engine122","engine121","engine120")]
from lattice import key,mid,width,word_support,intersection
from local_overlap_fusion import overlap,conflict
from multiview125 import group
from overlap_metrics124 import overlap_metrics
from evidence124 import load_logs
from evidence_joint129 import fetch_log

def evidence(base,views):
    rows=defaultdict(list)
    for name,v in views.items():
        if v.get("failed"):continue
        for w in v["words"]:
            if not key(w) or not .035<=width(w)<=1.6:continue
            if not any(a<=mid(w)<b for a,b in v["cores"]):continue
            if not overlap(w,v["turns"]):continue
            rows[key(w)].append((w,name,group(v["family"]),v["turns"]))
    clusters=[]
    for token,obs in rows.items():
        cur=[]
        for q in sorted(obs,key=lambda q:mid(q[0])):
            if cur and mid(q[0])-mid(cur[0][0])>.24:clusters.append(cur);cur=[]
            cur.append(q)
        if cur:clusters.append(cur)
    proposals=[]
    for c in clusters:
        by=defaultdict(list)
        for w,n,g,t in c:by[w["speaker"]].append((w,n,g,t))
        def strength(q):return (len({x[2] for x in q}),len({x[1] for x in q}))
        ranks=sorted(by,key=lambda s:strength(by[s]),reverse=True)
        who=ranks[0];q=by[who];nf,nv=strength(q)
        opp=max((strength(by[k]) for k in ranks[1:]),default=(0,0))
        center=sorted(mid(x[0]) for x in q)[len(q)//2]
        w,n,g,t=min(q,key=lambda x:abs(mid(x[0])-center))
        proposals.append(dict(word=w,turns=t,families=nf,views=nv,opposed=opp,
            competing=ranks[1:],all=c))
    return proposals

def recover(base,turns,views,policy="strict"):
    if policy not in ("strict","gap","conditioned-consensus","replace"):raise ValueError("policy")
    out=[dict(w) for w in base];stats=Counter();proposals=evidence(base,views)
    def nearby(p,q,dt=.32):return key(p)==key(q) and abs(mid(p)-mid(q))<=dt
    def support(p):
        # Corroboration of exact existing token/voice by independent
        # source families, not lexically related but different words.
        return {g for q in proposals for w,n,g,t in q["all"] if w["speaker"]==p.get("speaker") and nearby(p,w)}
    initial_support=[support(p) for p in out]
    def neighbors(w,side):
        who=w["speaker"];x=mid(w)
        return [p for p,s in zip(base,initial_support) if p.get("speaker")==who and s and .06<side*(mid(p)-x)<=1.2]
    def exact(w):return [(i,p) for i,p in enumerate(out) if nearby(p,w,.40)]
    used=set()
    # Resolve identity using native token equality and local support.
    for q in sorted(proposals,key=lambda z:(-z["families"],-z["views"],mid(z["word"]))):
        w=q["word"];who=w["speaker"];ex=exact(w)
        if len(ex)!=1 or q["opposed"]!=(0,0):continue
        i,p=ex[0]
        if i in used or p.get("speaker")==who:continue
        s=word_support(p,q["turns"]);original=word_support(p,turns)
        if s.get(who,0)<.66 or len([k for k,v in s.items() if v>=.18])<2:continue
        if p.get("speaker") is None or (q["families"]>=2 and len([k for k,v in original.items() if v>=.18])>=2 and not initial_support[i]):
            out[i]=dict(p,speaker=who);used.add(i);stats["identity"]+=1
    # Strong multi-view gap evidence may recover a missing word even
    # when the first pass has omitted BOTH speakers' words at that time.
    for q in sorted(proposals,key=lambda z:(-z["families"],-z["views"],mid(z["word"]))):
        w=q["word"];who=w["speaker"];s=word_support(w,q["turns"])
        if q["opposed"]!=(0,0):stats["opposed"]+=1;continue
        if exact(w):stats["alreadyObserved"]+=1;continue
        strong=q["families"]>=2
        consensual=q["views"]>=2 and s.get(who,0)>=.85
        a,b=neighbors(w,-1),neighbors(w,1)
        if not strong and not (policy in ("conditioned-consensus","replace") and consensual and a and b):
            stats["insufficientVotes"]+=1;continue
        conflicts=[(i,p) for i,p in enumerate(out) if p.get("speaker") in (None,who) and conflict(p,w)]
        other=any(p.get("speaker") not in (None,who) and intersection(p,w)>.025 for p in out)
        if conflicts:
            # Only replace one unsupported, co-active original word if
            # same-voice native anchor sequences exist on both sides.
            if policy=="replace" and strong and a and b and len(conflicts)==1:
                i,p=conflicts[0]
                if i<len(base) and i not in used and p.get("speaker")==who and not initial_support[i] and abs(mid(p)-mid(w))<=.20 and other and overlap(p,q["turns"]):
                    out[i]=dict(w);used.add(i);stats["substituted"]+=1;continue
            stats["sameVoiceConflict"]+=1;continue
        if not other and (policy=="strict" or not strong or s.get(who,0)<.78):
            stats["noOtherLexicalVoice"]+=1;continue
        if not other:stats["recoveredDoubleGap"]+=1
        out.append(dict(w));stats["added"]+=1
    assert len(out)>=len(base)
    # Candidate may change only a genuinely co-active original word.
    for i,p in enumerate(base):
        if out[i]!=p:
            assert (i in used and any(overlap(out[i],q["turns"]) for q in proposals))
    return sorted(out,key=lambda w:(w["start"],w["end"],-1 if w.get("speaker") is None else w["speaker"])),dict(stats)

def test():
    t=[dict(start=0.,end=3.,speaker=0),dict(start=1.,end=2.,speaker=1)]
    base=[dict(text="before",start=.1,end=.4,speaker=0)]
    new=dict(text="yes",start=1.2,end=1.4,speaker=1)
    def v(f,w):return dict(family=f,words=w,turns=t,cores=[(1.,2.)],seconds=1.)
    views={"a":v("packed",[new]),"b":v("tasnet",[new])}
    assert len(recover(base,t,views,"strict")[0])==1
    assert len(recover(base,t,views,"gap")[0])==2
    # Two reads from one correlated family cannot generate a double gap.
    views["b"]=v("conditioned",[new])
    assert len(recover(base,t,views,"gap")[0])==1
    print("EVENT_LATTICE130_TESTS_PASS",flush=True)

def replay(name,e):
    sets=[("native",),("native","direct","packed-hard"),("native","packed-primed"),("native","adaptive","tasnet"),tuple(e["views"])]
    seen=set()
    for keys in sets:
        if keys in seen or any(k not in e["views"] for k in keys):continue
        seen.add(keys);v={k:e["views"][k] for k in keys}
        for policy in ("strict","gap","conditioned-consensus","replace"):
            tick=time.monotonic();out,stats=recover(e["base"],e["turns"],v,policy)
            # Cost of actual observed streams, conservatively count shared
            # prep multiple times; no claim of desktop speed.
            elapsed=e["baseSeconds"]+sum(x["seconds"] for x in v.values())+time.monotonic()-tick
            print("EVENT130_RESULT",json.dumps(dict(run=name,case=e["case"],views=list(keys),policy=policy,metrics=overlap_metrics(e["ref"],out,e["turns"]),seconds=elapsed,speed=e["duration"]/elapsed,stats=stats)),flush=True)

if __name__=="__main__":
    test()
    if "--github" in sys.argv:
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)
            for name,ids in (("packed125",[163876824871,163876825256]),("harmonic126",[163880251789,163880252071])):
                paths=[]
                for j in ids:
                    f=p/f"{j}.log";fetch_log(j,f);paths.append(f)
                for case,e in sorted(load_logs(paths).items()):replay(name,e)
