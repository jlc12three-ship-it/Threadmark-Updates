"""Development-only overlap result reducer. Accept complete, paired real
benchmark logs; never use missing cases as zero-error recordings.
Does not confer a desktop release or a holdout qualification.
"""
from collections import defaultdict
from pathlib import Path
import json,sys,math
CASES={"MapTask-q2nc1","MapTask-q3ec4","MapTask-q4nc4","AMI-ES2004a","AMI-ES2011a","AMI-ES2009a"}
def parse_files(paths):
    groups=defaultdict(dict)
    for path in paths:
        for line in Path(path).read_text(encoding="utf-8",errors="replace").splitlines():
            for tag in ("OVERLAP124","PAIR124"):
                mark=tag+" {"
                if mark not in line:continue
                x=json.loads("{"+line.split(mark,1)[1])
                if x["case"] not in CASES:raise ValueError("unfrozen development case: "+x["case"])
                baseline=x["baseline"]
                if tag=="PAIR124":
                    variants=[("direct-pair",x["seconds"],x["final"])]
                else:
                    variants=[(x["separator"]+"-"+v["mode"],v["seconds"],v["metrics"]) for v in x["variants"]]
                for mode,t,m in variants:
                    if x["case"] in groups[mode]:raise ValueError("duplicate case: "+mode+"/"+x["case"])
                    groups[mode][x["case"]]=dict(base=baseline,metrics=m,seconds=t,baselineSeconds=x["baselineSeconds"],verificationFailure=x.get("verificationFailure",False))
    return groups
def aggregate(rows,kind,seconds_key):
    n=o=e=d=lm=sm=ins=0;duration=0.;secs=0.
    for x in rows:
        m=x[kind];r=m["reference"];ov=m["overlapReference"]
        if not (isinstance(r,int) and r>0 and isinstance(ov,int) and 0<=ov<=r):raise ValueError("invalid reference counts")
        ed=m["edits"];errors=sum(ed.get(k,0) for k in ("deletions","substitutions","insertions"))
        if any(not isinstance(ed.get(k,0),int) or ed.get(k,0)<0 for k in ("deletions","substitutions","insertions","correct")):raise ValueError("invalid edit counts")
        if sum(ed.get(k,0) for k in ("deletions","substitutions","correct"))!=r:raise ValueError("reference alignment mismatch")
        if not (0<=m["overlapTimeSpeakerCorrect"]<=m["overlapTimeLexicalMatched"]<=ov and 0<=m["overlapChronologicalErrors"]<=ov):raise ValueError("overlap token conservation violated")
        t=x[seconds_key];assert isinstance(t,(int,float)) and math.isfinite(t) and t>0
        n+=r;o+=ov;e+=errors;d+=m["overlapChronologicalErrors"];lm+=m["overlapTimeLexicalMatched"];sm+=m["overlapTimeSpeakerCorrect"];ins+=ed.get("insertions",0);duration+=120;secs+=t
    if not n or not o:raise ValueError("missing overlap denominator")
    return dict(reference=n,overlapReference=o,wer=100*e/n,overlapReferenceError=100*d/o,overlapTimedLexicalMiss=100*(o-lm)/o,overlapTimedSpeakerMiss=100*(o-sm)/o,insertions=ins,speed=duration/secs)
def reduce(groups):
    out={}
    for mode,rows in groups.items():
        missing=sorted(CASES-set(rows));failed=sorted(k for k,v in rows.items() if v["verificationFailure"])
        if missing or failed:
            out[mode]=dict(status="incomplete",missing=missing,verificationFailures=failed,validCases=len(rows)-len(failed));continue
        base=aggregate(rows.values(),"base","baselineSeconds");final=aggregate(rows.values(),"metrics","seconds")
        families={}
        for prefix in ("AMI","MapTask"):
            group=[v for k,v in rows.items() if k.startswith(prefix)]
            families[prefix]=dict(baseline=aggregate(group,"base","baselineSeconds"),candidate=aggregate(group,"metrics","seconds"))
        exact=all(v["base"]["reference"]==v["metrics"]["reference"] and v["base"]["overlapReference"]==v["metrics"]["overlapReference"] for v in rows.values())
        if not exact:raise ValueError("reference drift")
        # Development gate only, warm auxiliary models, cold native decoder.
        # Require pooled and each representative family to meet overlap target;
        # total WER/speed plus nonregression in lexical insertion and attribution.
        overlap=all(q["candidate"]["overlapReferenceError"]<=25 and q["candidate"]["overlapTimedSpeakerMiss"]<=25 for q in families.values())
        passes=overlap and final["wer"]<10 and final["speed"]>=5 and final["insertions"]<=base["insertions"]
        out[mode]=dict(status="measured",developmentTargetMet=passes,overlapTargetMet=overlap,baseline=base,candidate=final,families=families)
    return out
def test():
    a=dict(reference=100,overlapReference=20,edits=dict(correct=92,deletions=5,substitutions=3,insertions=1),overlapChronologicalErrors=4,overlapTimeLexicalMatched=17,overlapTimeSpeakerCorrect=16)
    v=dict(base=a,metrics=a,seconds=20.,baselineSeconds=21.,verificationFailure=False)
    assert reduce({"test":{"AMI-ES2004a":v}})["test"]["status"]=="incomplete"
    rows={k:v for k in CASES};r=reduce({"test":rows})["test"]
    assert r["candidate"]["overlapReferenceError"]==20 and r["developmentTargetMet"]
    rows=dict(rows);rows["AMI-ES2004a"]=dict(v,verificationFailure=True)
    assert reduce({"test":rows})["test"]["status"]=="incomplete"
    print("OVERLAP_GATE_TESTS_PASS",flush=True)
if __name__=="__main__":
    test()
    if len(sys.argv)>1:print(json.dumps(reduce(parse_files(sys.argv[1:])),indent=2))
