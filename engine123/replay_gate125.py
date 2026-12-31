"""Offline bounded policy shortlist; never production qualification.
Only fixed development evidence is accepted. Require paired improvement
in BOTH corpora, not a single favorable group. No reference is passed to
merge; scores only rank finished candidate policies.
"""
from pathlib import Path
import sys,json,time
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/p) for p in ("engine123","engine122","engine121","engine120")]
from evidence124 import load_logs,CASES,ceiling
from multiview125 import merge
from local_overlap_fusion import local_merge
from overlap_metrics124 import overlap_metrics

def aggregate(rows):
    n=sum(m["reference"] for m,s,d in rows);ov=sum(m["overlapReference"] for m,s,d in rows)
    ds=sum(m["overlapChronologicalErrors"] for m,s,d in rows)
    good=sum(m["overlapTimeSpeakerCorrect"] for m,s,d in rows)
    exc=sum(m["exclusiveTimedSpeakerCorrect"] for m,s,d in rows)
    edits={k:sum(m["edits"].get(k,0) for m,s,d in rows) for k in ("insertions","deletions","substitutions")}
    return dict(reference=n,overlap=ov,wer=100*sum(edits.values())/n,
                overlapDS=100*ds/max(1,ov),speakerMiss=100*(ov-good)/max(1,ov),
                exclusiveCorrect=exc,**edits,speed=sum(d for m,s,d in rows)/sum(s for m,s,d in rows),
                minClipSpeed=min(d/s for m,s,d in rows))

def evaluate(evidence):
    if set(evidence)!=CASES:raise ValueError("all six development cases are required")
    base={c:(overlap_metrics(e["ref"],e["base"],e["turns"]),e["baseSeconds"],e["duration"]) for c,e in evidence.items()}
    families=("AMI","MapTask")
    groups=lambda rows:{family:aggregate([r for c,r in rows.items() if c.startswith(family+"-")]) for family in families}
    baseline=groups(base);print("REPLAY_GATE125_BASE",json.dumps(baseline),flush=True)
    # Fixed shortlist based on distinct preprocessing families; no huge
    # reference-driven search or per-recording choice of best decoder.
    policies=[("direct",),("packed-hard",),("packed-soft-primed",),("adaptive",),("tasnet",),
              ("native","direct","adaptive"),("native","packed-hard","adaptive"),
              ("native","direct","tasnet"),("native","packed-hard","tasnet"),
              ("native","direct","packed-hard","adaptive","tasnet")]
    rows=[]
    for names in policies:
        rr={}
        for c,e in evidence.items():
            if any(name not in e["views"] or e["views"][name]["failed"] for name in names):break
            v={name:e["views"][name] for name in names}
            tick=time.monotonic()
            if len(v)==1:
                q=next(iter(v.values()))
                out,_,stats=local_merge(e["base"],q["words"],q["turns"],q["cores"],False)
            else:out,stats=merge(e["base"],e["turns"],v,True,2,False)
            cost=e["baseSeconds"]+sum(q["seconds"] for q in v.values())+time.monotonic()-tick
            rr[c]=(overlap_metrics(e["ref"],out,e["turns"]),cost,e["duration"])
        if len(rr)!=len(CASES):continue
        paired=groups(rr)
        # Preserve baseline quality and speed within both independent
        # development families. This is stricter than optimizing total
        # overlap pooled across all clips.
        qualifies=all(paired[f]["wer"]<=baseline[f]["wer"] and
            paired[f]["exclusiveCorrect"]>=baseline[f]["exclusiveCorrect"] and
            paired[f]["overlapDS"]<baseline[f]["overlapDS"] and
            paired[f]["speakerMiss"]<baseline[f]["speakerMiss"] and
            paired[f]["minClipSpeed"]>=5 for f in families)
        target=qualifies and all(paired[f]["overlapDS"]<=25 and paired[f]["speakerMiss"]<=25 for f in families)
        row=dict(policy="+".join(names),corpora=paired,pairedNonRegression=qualifies,overlapTargetOnDev=target)
        print("REPLAY_GATE125_POLICY",json.dumps(row),flush=True);rows.append(row)
    return rows

if __name__=="__main__":
    if len(sys.argv)>1:evaluate(load_logs(sys.argv[1:]))
    else:
        q=dict(reference=100,overlapReference=20,overlapChronologicalErrors=5,
               overlapTimeSpeakerCorrect=15,exclusiveTimedSpeakerCorrect=75,
               edits=dict(insertions=1,deletions=4,substitutions=3))
        r=aggregate([(q,10,100)])
        assert r["wer"]==8 and r["speakerMiss"]==25 and r["speed"]==10
        print("REPLAY_GATE125_TESTS_PASS")
