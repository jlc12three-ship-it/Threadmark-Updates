"""Exact-text, exact-timing and exact-label pipeline comparisons."""
from pathlib import Path
import sys,os,json
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/'engine120'),str(ROOT/'engine119'),str(ROOT/'engine118'),str(ROOT/'engine114'),str(ROOT/'prior/speech'),str(APP/'engine'),str(APP)]
from rapid_qa import ready
from fixtures import DIR,test_set
from measure import run
from meeting_fast import prepare
from meeting_compare import matched_score
from voice_patch import memo,prefetch
case=os.environ["QA_CASE"];ref=None
if case=="italian":
    test_set("it_it",85,skip=69);args=dict(loc="it_it",lang="it",n=0,model="rapid",flags=("--detail","efficient"))
else:
    meeting,kind={"easy":("ES2004a","balanced"),"hard":("ES2011a","balanced"),"fresh":("ES2009a","balanced"),"dominant":("ES2004a","dominant")}[case]
    ref=prepare(meeting,DIR,kind);args=dict(loc="meeting",lang="en",n=0,model="rapid",flags=("--detail","efficient"))
ready()
names=("run.py","inference.py","voice_runtime.py","refine_short_turns.py","recluster_speakers.py")
original={APP/"engine"/p:(APP/"engine"/p).read_bytes() for p in names}
def evaluate(policy):
    for p,b in original.items():p.write_bytes(b)
    if policy in ("memo","both"):memo(APP)
    if policy in ("prefetch","both"):prefetch(APP)
    doc,row=run(policy,**args)
    sp=matched_score(doc,ref) if ref else None
    print("VOICE_SPEED120",json.dumps(dict(case=case,policy=policy,stats=row,speaker=sp)),flush=True)
    return doc,row,sp
base,stats,sp=evaluate("released")
for policy in (("both",) if case=="italian" else ("memo","both")):
    doc,row,speaker=evaluate(policy)
    assert doc["segments"]==base["segments"],"Transcript, timestamps, review or labels differ"
    assert row["wer"]==stats["wer"] and row["timings"]["native_windows"]==stats["timings"]["native_windows"]
    if case=="italian":assert "voiceMemoCalls" not in row["timings"] and "prefetchedVoice" not in row["timings"]
    print("VOICE_SPEED_PAIR120",json.dumps(dict(case=case,policy=policy,speedup=round(stats["seconds"]/row["seconds"],3),exact=True)),flush=True)
