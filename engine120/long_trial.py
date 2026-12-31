"""Candidate long multi-speaker path and exact mode regressions."""
from pathlib import Path
import sys,os,json
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/'engine120'),str(ROOT/'engine119'),str(ROOT/'engine118'),str(ROOT/'engine114'),str(ROOT/'prior/speech'),str(APP/'engine'),str(APP)]
from fixtures import DIR
from rapid_qa import ready
from measure import run
from meeting_fixed import prepare
from meeting_compare import matched_score
from overlay import apply
case=os.environ["QA_CASE"]
duration=420 if case=="long" else 120
ref=prepare("ES2002a" if case=="long" else "ES2006a",DIR,720 if case=="long" else 360,duration)
args=dict(loc="meeting",lang="en",n=0 if case=="long" else 4,model="rapid",flags=("--detail","efficient" if case=="long" else "thorough"))
ready();a,old=run("11.9",**args)
apply(APP,ROOT/"engine120/release-changes.json")
b,new=run("12.0 candidate",**args)
sa=matched_score(a,ref);sb=matched_score(b,ref)
print("LONG120",json.dumps(dict(case=case,baseline=old,candidate=new,speakerBefore=sa,speakerAfter=sb,primaryExact=a["segments"]==b["segments"])),flush=True)
assert new["wer"]<=old["wer"] and sb["correct"]>=sa["correct"]
if case=="thorough":assert a["segments"]==b["segments"] and "local_bounded" not in new["timings"]
