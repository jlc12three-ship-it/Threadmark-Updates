"""New real recordings and exact original baseline; gate no net word/speaker regression."""
from pathlib import Path
import sys,os,json
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/'engine120'),str(ROOT/'engine119'),str(ROOT/'engine118'),str(ROOT/'engine114'),str(ROOT/'prior/speech'),str(APP/'engine'),str(APP)]
from rapid_qa import ready
from fixtures import DIR,test_set
from measure import run
from meeting_fixed import prepare
from meeting_compare import matched_score
from bounded_patch import bounded
from scoring import reference_rows,hypothesis_rows,diagnose
case=os.environ["QA_CASE"];ref=None
if case=="italian":
    test_set("it_it",110,skip=91);args=dict(loc="it_it",lang="it",n=0,model="rapid",flags=("--detail","efficient"))
elif case=="solo":
    test_set("en_us",130,skip=165);args=dict(loc="en_us",lang="en",n=1,model="rapid",flags=("--detail","efficient"))
else:
    ref=prepare(case,DIR,360,180);args=dict(loc="meeting",lang="en",n=0,model="rapid",flags=("--detail","efficient"))
ready()
a,old=run("11.9",**args)
bounded(APP)
b,new=run("bounded local candidate",**args)
stats=dict(case=case,baseline=old,candidate=new,primaryExact=a["segments"]==b["segments"])
if ref is not None:
    stats["speakerBefore"]=matched_score(a,ref);stats["speakerAfter"]=matched_score(b,ref)
    stats["errorsBefore"]=diagnose(reference_rows(ref),hypothesis_rows(a))
    stats["errorsAfter"]=diagnose(reference_rows(ref),hypothesis_rows(b))
    print("BOUNDED120",json.dumps(stats),flush=True)
    # Explicitly score all original speech and reject any worse WER or
    # reduction in correctly attributed human reference words.
    assert new["wer"]<=old["wer"] and stats["speakerAfter"]["correct"]>=stats["speakerBefore"]["correct"]
else:
    print("BOUNDED120",json.dumps(stats),flush=True)
    assert a["segments"]==b["segments"] and "local_bounded" not in new["timings"]
