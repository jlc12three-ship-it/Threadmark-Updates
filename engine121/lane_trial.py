"""Research-only thread rebalancing after 12.0 moved voice vectors into prefetch.
Each configuration gets exact same audio and verified installed models.
"""
from pathlib import Path
import os,sys,json
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/p) for p in ("engine121","engine120","engine119","engine118","engine114","prior/speech")]+[str(APP/"engine"),str(APP)]
from fixtures import DIR
from measure import run
from meeting_compare import matched_score
from meeting_fast import prepare
from rapid_qa import ready
import maptask
from patch import swap
# Research switch, only English Rapid multi-speaker in this isolated copy.
def enable(app):
    p=app/"engine/inference.py"
    swap(p,'    cap = 6\n    if model in', '''    test=os.getenv("THREADMARK_TEST_RECOG_LANES")
    if (test in ("3","4") and cores==4 and mode=="balanced"
            and model=="rapid" and os.getenv("THREADMARK_LANGUAGE","en")=="en"
            and os.getenv("THREADMARK_DETAIL")=="efficient" and not single_speaker):
        return int(test)
    cap = 6
    if model in''')
    p=app/"engine/speaker_turns.py"
    swap(p,"    threads = min(2, thread_budget('base.en'))",'''    threads = min(2, thread_budget('base.en'))
    import os
    if (os.getenv("THREADMARK_TEST_RECOG_LANES") in ("3","4")
            and os.getenv("THREADMARK_MODEL_ID")=="rapid"
            and os.getenv("THREADMARK_LANGUAGE","en")=="en"
            and os.getenv("THREADMARK_DETAIL")=="efficient"):
        threads=1''')
ready()
assert os.cpu_count()==4,"lane-policy trial only on 4 logical CPU"
enable(APP)
case=os.environ["QA_CASE"]
if case=="maptask":
    ref=maptask.prepare(("q2nc1",30,120),DIR,APP/"models"/"fixture-lab")
else:
    ref=prepare({"easy":"ES2004a","hard":"ES2011a","fresh":"ES2009a"}[case],DIR,"balanced")
args=dict(loc="meeting",lang="en",n=0,model="rapid",flags=("--detail","efficient"))
out={}
# Reverse candidate order on alternate fixtures to reduce warm-cache bias.
order=(2,3,4) if case in ("easy","maptask") else (4,3,2)
for lanes in order:
    os.environ.pop("THREADMARK_TEST_RECOG_LANES",None)
    if lanes!=2:os.environ["THREADMARK_TEST_RECOG_LANES"]=str(lanes)
    doc,result=run(f"12.0 {lanes} recognition lanes",**args)
    assert result["timings"]["threads"]==lanes
    out[str(lanes)]=dict(perf=result,attribution=matched_score(doc,ref))
    print("LANE121_CASE",json.dumps(dict(case=case,lanes=lanes,**out[str(lanes)])),flush=True)
print("LANE121",json.dumps(dict(case=case,variants=out)),flush=True)
