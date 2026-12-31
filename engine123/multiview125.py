"""Conservative overlap-only cross-view voting, replayable on acoustic
evidence without models. Reference is used only in CLI reporting.
"""
from pathlib import Path
import sys,json,time,math
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/p) for p in ("engine123","engine122","engine121","engine120")]
from collections import defaultdict,Counter
from lattice import key,mid,width,word_support,intersection
from local_overlap_fusion import overlap,conflict
from evidence124 import load_logs,ceiling
from overlap_metrics124 import overlap_metrics

def group(family):
    # These are correlated acoustic views, not independent confidence.
    # Do not count native, packed, direct or their mask variants as votes
    # from different models. Independent separator implementations are
    # distinct preprocessing streams, but share a downstream ASR model.
    return "conditioned" if family in ("native","conditioned","packed") else family

def merge(base,turns,views,repair_identity=True,min_groups=2,allow_single=False):
    out=[dict(w) for w in base];stats=Counter();candidates=defaultdict(list)
    for name,v in views.items():
        if v.get("failed"):continue
        for w in v["words"]:
            if not key(w) or not .035<=width(w)<=1.6:continue
            if not any(a<=mid(w)<b for a,b in v["cores"]):continue
            if not overlap(w,v["turns"]):continue
            candidates[key(w)].append((w,group(v["family"]),name,v["turns"]))
    clusters=[]
    for token,rows in candidates.items():
        rows=sorted(rows,key=lambda z:mid(z[0]))
        # Bounded width grouping keeps nearby repeated words distinct.
        current=[]
        for item in rows:
            if current and mid(item[0])-mid(current[0][0])>.26:
                clusters.append(current);current=[]
            current.append(item)
        if current:clusters.append(current)
    proposals=[]
    for c in clusters:
        votes=defaultdict(set);by=defaultdict(list)
        for w,g,n,t in c:
            who=w["speaker"];votes[who].add(g);by[who].append((w,g,n,t))
        ranking=sorted(votes,key=lambda s:(-len(votes[s]),s))
        who=ranking[0];strength=len(votes[who]);opposed=len(votes[ranking[1]]) if len(ranking)>1 else 0
        if strength<=opposed:stats["ambiguous"]+=1;continue
        # Pick a real acoustic token nearest the median timing, never
        # synthesize text or move original word timing.
        q=by[who];center=sorted(mid(x[0]) for x in q)[len(q)//2]
        w,g,n,t=min(q,key=lambda x:abs(mid(x[0])-center))
        if strength<min_groups:
            if not allow_single or opposed or len({x[2] for x in q})<2:continue
        proposals.append((strength,opposed,w,t))
    for strength,opposed,w,t in sorted(proposals,key=lambda q:(-q[0],q[1],mid(q[2]))):
        who=w["speaker"];near=[(i,p) for i,p in enumerate(out) if abs(mid(p)-mid(w))<=.55]
        exact=[(i,p) for i,p in near if key(p)==key(w)]
        if exact:
            # Do not create echoes; fix just the label when two distinct
            # processing streams agree, neither supports old label, and
            # the original word lies within genuine multi-voice activity.
            if len(exact)==1 and repair_identity and strength>=2 and opposed==0:
                i,p=exact[0];support=word_support(p,t)
                if p.get("speaker")!=who and abs(mid(p)-mid(w))<=.26 and support.get(who,0.)>=.70 and any(s!=who and v>=.18 for s,v in support.items()):
                    original=word_support(p,turns)
                    if len([s for s,v in original.items() if v>=.18])>=2 or p.get("speaker") is None:
                        out[i]=dict(p,speaker=who);stats["speakerCorrected"]+=1
            continue
        if any(p.get("speaker") in (None,who) and conflict(p,w) for i,p in near):stats["sameVoiceConflict"]+=1;continue
        if not any(p.get("speaker") not in (None,who) and intersection(p,w)>.025 for i,p in near):stats["noSimultaneousWord"]+=1;continue
        if strength<2 and word_support(w,t).get(who,0.)<.85:continue
        out.append(dict(w));stats["added"]+=1
    # Base words remain present at exact source clocks. Only label
    # corrections or native added tokens are permissible.
    assert len(out)>=len(base)
    return sorted(out,key=lambda w:(w["start"],w["end"],-1 if w.get("speaker") is None else w["speaker"])),dict(stats)

def test():
    turns=[dict(start=0.,end=5.,speaker=0),dict(start=1.,end=2.,speaker=1)]
    base=[dict(start=.1,end=.4,text="before",speaker=0),dict(start=1.1,end=1.5,text="hello",speaker=0)]
    new=dict(start=1.2,end=1.4,text="yes",speaker=1)
    def view(f,words):return dict(family=f,words=words,turns=turns,cores=[(1.,2.)],seconds=1.)
    v={"a":view("packed",[new]),"b":view("conditioned",[new])}
    assert len(merge(base,turns,v)[0])==2
    v["c"]=view("tasnet",[new])
    r,s=merge(base,turns,v);assert len(r)==3 and s["added"]==1 and r[0]==base[0]
    copy=dict(base[1],speaker=1)
    v={"a":view("packed",[copy]),"c":view("adaptive",[copy])}
    r,s=merge(base,turns,v);assert r[1]["speaker"]==1 and r[0]==base[0]
    v["d"]=view("native",[base[1]])
    # Opposing same-family evidence prevents speaker correction.
    assert merge(base,turns,v)[0][1]["speaker"]==0
    print("MULTIVIEW125_TESTS_PASS",flush=True)

if __name__=="__main__":
    test()
    if len(sys.argv)>1:
        for case,e in sorted(load_logs(sys.argv[1:]).items()):
            print("REPLAY125_BASE",json.dumps(dict(case=case,metrics=overlap_metrics(e["ref"],e["base"],e["turns"]),seconds=e["baseSeconds"])),flush=True)
            print("REPLAY125_CEILING",json.dumps(dict(case=case,**ceiling(e,list(e["views"])))),flush=True)
            for repair,allow in ((False,False),(True,False),(True,True)):
                t=time.monotonic();out,stats=merge(e["base"],e["turns"],e["views"],repair,2,allow)
                elapsed=time.monotonic()-t
                # Sum all incremental reads conservatively (shared
                # preparation counted repeatedly, not undercounted).
                total=e["baseSeconds"]+sum(v["seconds"] for v in e["views"].values())+elapsed
                print("REPLAY125_RESULT",json.dumps(dict(case=case,repair=repair,allowSingle=allow,metrics=overlap_metrics(e["ref"],out,e["turns"]),conservativeSpeed=e["duration"]/total,mergeSeconds=elapsed,stats=stats)),flush=True)
