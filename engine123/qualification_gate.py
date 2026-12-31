"""Qualification gate for *future* frozen Threadmark candidate reports.
This does not execute or inspect holdout audio. All tests below use synthetic
metadata only. Don't run actual holdout until development quality is credible.
"""
from pathlib import Path
from collections import defaultdict
import json,sys,math,re,copy
ROOT=Path(__file__).resolve().parents[1]
HASH=re.compile(r"^[a-f0-9]{64}$")
COMMIT=re.compile(r"^[a-f0-9]{40}$")
def expected(manifest):
    cases={}
    for family,source,entries in (
        ("maptask",manifest["mapTask"],manifest["mapTask"]["holdout"]),
        ("ami",manifest["ami"],manifest["ami"]["validatedHoldout"])):
        for name,start,duration in entries:
            cases[name]=dict(family=family,start=start,duration=duration,audioSHA256=source["audioSHA256"][name])
    return cases
def finite_num(v):
    return isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v)
def check(report,manifest):
    cases=expected(manifest);fail=[];warnings=[];all_rows=[]
    def require(ok,msg):
        if not ok:fail.append(msg)
    require(report.get("schema")==1,"unknown qualification schema")
    require(report.get("measurement")=="desktop-queue-end-to-end","not actual desktop queue timing")
    require(report.get("holdoutProtocol")==manifest["protocol"],"incorrect frozen corpus protocol")
    require(report.get("baselineVersion")=="12.0","wrong released comparator")
    frozen=report.get("candidateFreeze",{})
    require(bool(COMMIT.fullmatch(str(frozen.get("commit","")))),"missing frozen code commit")
    require(bool(HASH.fullmatch(str(frozen.get("configSHA256","")))),"missing frozen settings digest")
    model_hashes=frozen.get("modelSHA256",{})
    require(isinstance(model_hashes,dict) and bool(model_hashes) and all(HASH.fullmatch(str(v)) for v in model_hashes.values()),"missing model evidence")
    require(frozen.get("frozenBeforeAnyHoldoutInference") is True,"candidate not frozen first")
    require(report.get("upstreamTrainingExposure") in ("unknown","disclosed"),"missing upstream exposure disclosure")
    require(report.get("scope")=="english-mixed-microphone","wrong language/audio scope")
    rows=report.get("rows",[])
    if not isinstance(rows,list):return dict(passed=False,failures=fail+["bad rows"],repeats=[],samples=[])
    groups=defaultdict(dict);hardware=set()
    for i,r in enumerate(rows):
        try:
            name=r["case"];rep=r["repeat"];kind=r["kind"]
            if name not in cases or rep not in (1,2) or kind not in ("baseline","candidate"):
                require(False,f"unexpected row {i}");continue
            key=(name,rep)
            if kind in groups[key]:require(False,f"duplicate {key}/{kind}");continue
            groups[key][kind]=r
            c=cases[name]
            require(r.get("family")==c["family"],f"{key}/{kind}: family mismatch")
            require(r.get("duration")==c["duration"],f"{key}/{kind}: duration mismatch")
            require(r.get("audioSHA256")==c["audioSHA256"],f"{key}/{kind}: PCM hash mismatch")
            require(r.get("status")=="complete",f"{key}/{kind}: {r.get('status','missing status')}")
            require(r.get("queueTimerVerified") is True,f"{key}/{kind}: queue timing not verified")
            require(r.get("allLexicalOutputScored") is True,f"{key}/{kind}: lexical output not conserved/scored")
            require(r.get("noSilentSpeechOmission") is True,f"{key}/{kind}: speech coverage check missing/failed")
            hw=r.get("hardware",{})
            require(all(str(hw.get(k,"")).strip() for k in ("runnerInstance","cpu","logicalCores","physicalCores","ramBytes","osBuild")),f"{key}/{kind}: incomplete hardware")
            hardware.add(json.dumps(hw,sort_keys=True))
            require(finite_num(r.get("seconds")) and r["seconds"]>0,f"{key}/{kind}: bad elapsed")
            n=r.get("referenceWords");m=r.get("matchedTimedWords");a=r.get("correctTimedSpeakerWords")
            require(isinstance(n,int) and not isinstance(n,bool) and n>0,f"{key}/{kind}: bad reference count")
            require(isinstance(m,int) and isinstance(a,int) and 0<=a<=m<=n,f"{key}/{kind}: bad speaker counts")
            er=r.get("edits",{})
            require(all(isinstance(er.get(k),int) and not isinstance(er[k],bool) and er[k]>=0 for k in ("substitutions","insertions","deletions")),f"{key}/{kind}: invalid raw edit counts")
            require(isinstance(r.get("cpEdits"),int) and r["cpEdits"]>=0,f"{key}/{kind}: cpWER counts absent")
            require(isinstance(r.get("overlapReferenceWords"),int) and isinstance(r.get("overlapMatchedWords"),int) and 0<=r["overlapMatchedWords"]<=r["overlapReferenceWords"]<=n,f"{key}/{kind}: missing overlap words")
            if c["family"]=="ami":
                der=r.get("diarization",{})
                require(all(finite_num(der.get(k)) and der[k]>=0 for k in ("referenceSpeakerSeconds","missSeconds","falseAlarmSeconds","confusionSeconds","referenceOverlapSeconds","detectedOverlapSeconds")),f"{key}/{kind}: missing AMI DER components")
                require(der.get("referenceSpeakerSeconds",0)>0,f"{key}/{kind}: zero AMI reference activity")
        except (KeyError,TypeError,ValueError) as e:require(False,f"malformed row {i}: {type(e).__name__}")
    require(len(hardware)==1,"not all baseline/candidate repeats share one hardware instance")
    for name in cases:
        for rep in (1,2):
            key=(name,rep);pair=groups.get(key,{})
            require(set(pair)=={"baseline","candidate"},f"missing paired result {key}")
            if set(pair)=={"baseline","candidate"}:
                a,b=pair["baseline"],pair["candidate"]
                require(a.get("referenceWords")==b.get("referenceWords"),f"{key}: paired reference count mismatch")
                require(a.get("overlapReferenceWords")==b.get("overlapReferenceWords"),f"{key}: paired overlap count mismatch")
                require(a.get("referenceSHA256")==b.get("referenceSHA256") and bool(HASH.fullmatch(str(a.get("referenceSHA256","")))),f"{key}: reference digest mismatch")
    required_invalid={x[0] for x in manifest["icsi"]["holdout"]}|{x[0] for x in manifest["ami"]["invalidHoldout"]}
    invalid={r.get("case") for r in report.get("referencePreflightFailures",[]) if r.get("reason")} if isinstance(report.get("referencePreflightFailures",[]),list) else set()
    require(required_invalid<=invalid,"missing known reference-only failures")
    # Fail closed before doing aggregation over malformed/incomplete rows.
    if fail:return dict(passed=False,failures=fail,repeats=[],samples=[])
    summaries=[]
    for rep in (1,2):
        per={}
        for kind in ("baseline","candidate"):
            q=[groups[(name,rep)][kind] for name in cases]
            n=sum(r["referenceWords"] for r in q);seconds=sum(r["seconds"] for r in q)
            ed=sum(sum(r["edits"].values()) for r in q)
            correct=sum(r["correctTimedSpeakerWords"] for r in q);matched=sum(r["matchedTimedWords"] for r in q)
            der=[r["diarization"] for r in q if r["family"]=="ami"]
            denom=sum(x["referenceSpeakerSeconds"] for x in der)
            se=sum(x["missSeconds"]+x["falseAlarmSeconds"]+x["confusionSeconds"] for x in der)
            overlap=sum(r["overlapReferenceWords"] for r in q);overlap_match=sum(r["overlapMatchedWords"] for r in q)
            per[kind]=dict(duration=sum(r["duration"] for r in q),referenceWords=n,seconds=seconds,speed=sum(r["duration"] for r in q)/seconds,
                wer=ed/n,edits=ed,cpWER=sum(r["cpEdits"] for r in q)/n,correctTimedSpeakerWords=correct,matchedTimedWords=matched,
                speakerAccuracy=correct/max(1,matched),amiDER=se/denom,overlapReferenceWords=overlap,overlapMatchedWords=overlap_match)
            for r in q:
                all_rows.append(dict(case=r["case"],kind=kind,repeat=rep,speed=r["duration"]/r["seconds"],wer=sum(r["edits"].values())/r["referenceWords"],
                                     correctTimedSpeakerWords=r["correctTimedSpeakerWords"],matchedTimedWords=r["matchedTimedWords"]))
        a,b=per["baseline"],per["candidate"]
        require(a["duration"]==b["duration"]==manifest["qualificationCorpus"]["durationSeconds"],f"repeat {rep}: duration not frozen")
        require(a["referenceWords"]==b["referenceWords"]==manifest["qualificationCorpus"]["referenceTokens"],f"repeat {rep}: corpus word count not frozen")
        require(a["overlapReferenceWords"]==b["overlapReferenceWords"]==manifest["qualificationCorpus"]["overlapTokens"],f"repeat {rep}: corpus overlap count not frozen")
        require(b["speed"]>=manifest["target"]["minimumCorpusSpeed"],f"repeat {rep}: below speed target")
        require(b["wer"]<manifest["target"]["maximumCorpusWERRateExclusive"],f"repeat {rep}: WER not strictly below target")
        require(b["correctTimedSpeakerWords"]>=a["correctTimedSpeakerWords"] and b["speakerAccuracy"]>=a["speakerAccuracy"],f"repeat {rep}: speaker attribution regression")
        require(b["cpWER"]<=a["cpWER"] and b["amiDER"]<=a["amiDER"],f"repeat {rep}: speaker permutation WER or AMI DER regression")
        require(b["overlapMatchedWords"]>=a["overlapMatchedWords"],f"repeat {rep}: overlap coverage regression")
        summaries.append(dict(repeat=rep,**per))
    return dict(passed=not fail,failures=fail,repeats=summaries,samples=all_rows,
                releaseReady=False,note="Separate Windows installation, update, recovery, and live signed release gates are mandatory; this gate alone cannot publish.")
def synthetic_tests():
    # Non-audio synthetic metadata fixture distinct from actual manifest.
    m={"protocol":"test only","target":{"minimumCorpusSpeed":5.,"maximumCorpusWERRateExclusive":.1},
       "mapTask":{"holdout":[["test1",0,120]],"audioSHA256":{"test1":"1"*64}},
       "ami":{"validatedHoldout":[["test2",0,120]],"audioSHA256":{"test2":"2"*64},"invalidHoldout":[]},
       "icsi":{"holdout":[]},"qualificationCorpus":{"durationSeconds":240,"referenceTokens":200,"overlapTokens":20}}
    report=dict(schema=1,measurement="desktop-queue-end-to-end",holdoutProtocol="test only",baselineVersion="12.0",
        candidateFreeze=dict(commit="a"*40,configSHA256="b"*64,modelSHA256=dict(model="c"*64),frozenBeforeAnyHoldoutInference=True),
        upstreamTrainingExposure="unknown",scope="english-mixed-microphone",referencePreflightFailures=[],rows=[])
    hw=dict(runnerInstance="synthetic",cpu="synthetic",logicalCores=4,physicalCores=2,ramBytes=1024,osBuild="synthetic")
    for r in (1,2):
        for name,case in expected(m).items():
            for kind in ("baseline","candidate"):
                row=dict(case=name,repeat=r,kind=kind,**{k:case[k] for k in ("family","duration","audioSHA256")},status="complete",queueTimerVerified=True,allLexicalOutputScored=True,noSilentSpeechOmission=True,
                    hardware=hw,referenceSHA256="d"*64,seconds=50 if kind=="baseline" else 20,referenceWords=100,
                    matchedTimedWords=80 if kind=="baseline" else 95,correctTimedSpeakerWords=70 if kind=="baseline" else 90,
                    edits=dict(substitutions=5,insertions=0,deletions=15 if kind=="baseline" else 2),cpEdits=30 if kind=="baseline" else 12,
                    overlapReferenceWords=10,overlapMatchedWords=8 if kind=="baseline" else 9)
                if case["family"]=="ami":row["diarization"]=dict(referenceSpeakerSeconds=150,missSeconds=20 if kind=="baseline" else 10,falseAlarmSeconds=1,confusionSeconds=2,referenceOverlapSeconds=20,detectedOverlapSeconds=15)
                report["rows"].append(row)
    assert check(report,m)["passed"]
    bad=copy.deepcopy(report);bad["rows"][1]["seconds"]=50;assert not check(bad,m)["passed"]
    bad=copy.deepcopy(report);bad["rows"][1]["edits"]["deletions"]=8;assert not check(bad,m)["passed"]
    bad=copy.deepcopy(report);bad["rows"][1]["queueTimerVerified"]=False;assert not check(bad,m)["passed"]
    bad=copy.deepcopy(report);bad["rows"].pop();assert not check(bad,m)["passed"]
    bad=copy.deepcopy(report);bad["rows"][1]["correctTimedSpeakerWords"]=1;assert not check(bad,m)["passed"]
    print("QUALIFICATION_GATE_SYNTHETIC_TESTS_PASS")
if __name__=="__main__":
    if len(sys.argv)==1:synthetic_tests()
    else:
        manifest=json.loads((ROOT/"engine121/holdout.json").read_text());report=json.loads(Path(sys.argv[1]).read_text())
        result=check(report,manifest);print(json.dumps(result,indent=2));raise SystemExit(0 if result["passed"] else 1)
