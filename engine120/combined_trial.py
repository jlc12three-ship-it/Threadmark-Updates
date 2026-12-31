"""Paired qualification of only the useful changes: bounded gaps and prefetch."""
from pathlib import Path
import sys,os,json
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/'engine120'),str(ROOT/'engine119'),str(ROOT/'engine118'),str(ROOT/'engine114'),str(ROOT/'prior/speech'),str(APP/'engine'),str(APP)]
from rapid_qa import ready
from fixtures import DIR,test_set
from measure import run
from meeting_fixed import prepare as fixed
from meeting_fast import prepare
from meeting_compare import matched_score
from bounded_patch import bounded
from voice_patch import prefetch
case=os.environ["QA_CASE"];ref=None
if case=="italian":
    test_set("it_it",85,skip=69);args=dict(loc="it_it",lang="it",n=0,model="rapid",flags=("--detail","efficient"))
elif case=="solo":
    test_set("en_us",75,skip=23);args=dict(loc="en_us",lang="en",n=1,model="rapid",flags=("--detail","efficient"))
else:
    if case.startswith("ES"):ref=fixed(case,DIR,180,180)
    else:
        meeting,kind={"easy":("ES2004a","balanced"),"hard":("ES2011a","balanced"),"fresh":("ES2009a","balanced"),"dominant":("ES2004a","dominant")}[case]
        ref=prepare(meeting,DIR,kind)
    args=dict(loc="meeting",lang="en",n=0,model="rapid",flags=("--detail","efficient"))
ready()
a,old=run("11.9",**args)
bounded(APP);prefetch(APP)
b,new=run("combined candidate",**args)
stats=dict(case=case,baseline=old,candidate=new,primaryExact=a["segments"]==b["segments"])
if ref is not None:
    stats["speakerBefore"]=matched_score(a,ref);stats["speakerAfter"]=matched_score(b,ref)
    print("COMBINED120",json.dumps(stats),flush=True)
    assert new["wer"]<=old["wer"] and stats["speakerAfter"]["correct"]>=stats["speakerBefore"]["correct"]
else:
    print("COMBINED120",json.dumps(stats),flush=True)
    assert a["segments"]==b["segments"] and "local_bounded" not in new["timings"] and "prefetchedVoice" not in new["timings"]
