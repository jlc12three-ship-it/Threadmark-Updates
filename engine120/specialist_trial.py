"""Evaluate English-specific acoustic weights vs exact release, no source promotion."""
from pathlib import Path
import sys,os,json
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/'engine120'),str(ROOT/'engine119'),str(ROOT/'engine118'),str(ROOT/'engine114'),str(ROOT/'prior/speech'),str(APP/'engine'),str(APP)]
from rapid_qa import ready
from fixtures import DIR
from measure import run
from meeting_fast import prepare
from meeting_compare import matched_score
from patch import patch
import specialist
case=os.environ["QA_CASE"]
meeting,kind={"easy":("ES2004a","balanced"),"hard":("ES2011a","balanced"),"fresh":("ES2009a","balanced"),"heldout":("ES2010a","balanced")}[case]
ref=prepare(meeting,DIR,kind);ready();specialist.prepare(APP/"models")
args=dict(loc="meeting",lang="en",n=0,model="rapid",flags=("--detail","efficient"))
files=[APP/"engine"/name for name in ("run.py","rapid_backend.py","transcription_overlap.py","inference.py")]
original={p:p.read_bytes() for p in files}
def evaluate(policy):
    for p,data in original.items():p.write_bytes(data)
    for name in ("local_gap.py","gain_lab.py"):(APP/"engine"/name).unlink(missing_ok=True)
    if policy!="released":specialist.select(APP)
    if policy=="v2_local_short":
        patch(APP,"local")
        specialist.short_schedule(APP)
    doc,row=run(policy,**args);speaker=matched_score(doc,ref)
    print("SPECIALIST120",json.dumps(dict(case=case,policy=policy,stats=row,speaker=speaker)),flush=True)
    return doc,row,speaker
a,base,sp=evaluate("released")
for policy in ("v2","v2_local_short"):
    doc,row,speaker=evaluate(policy)
    assert row["audio"]==base["audio"] and row["reference"]==base["reference"]
    print("SPECIALIST_PAIR120",json.dumps(dict(case=case,policy=policy,speedup=round(base["seconds"]/row["seconds"],3),wer_delta=round(row["wer"]-base["wer"],2),correct_delta=speaker["correct"]-sp["correct"])),flush=True)
