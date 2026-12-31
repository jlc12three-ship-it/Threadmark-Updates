"""Reference preflight only. No ASR predictions on reserved qualification clips."""
from pathlib import Path
import os,sys,json,tempfile
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/p) for p in ("engine121","engine120","engine118")]
import maptask,icsi,ami_holdout
family=os.environ["QA_CASE"]
manifest=json.loads((ROOT/"engine121/holdout.json").read_text())
failures=0;passed=0
with tempfile.TemporaryDirectory() as d:
    temp=Path(d);directory=temp/"fixture"
    cases=manifest["mapTask" if family=="maptask" else family]["holdout"]
    if family=="maptask":
        cases+=list(maptask.DEV)
    for case in cases:
        try:
            rows=maptask.prepare(case,directory,temp/"cache") if family=="maptask" else (ami_holdout.prepare(case,directory) if family=="ami" else icsi.prepare(case,directory))
            passed+=1
            print("HOLDOUT121_PREFLIGHT",json.dumps(dict(family=family,case=case,passed=True,referenceUnits=len(rows),speechSpeakers=len({w[3] for w in rows}))),flush=True)
        except Exception as e:
            failures+=1
            print("HOLDOUT121_PREFLIGHT",json.dumps(dict(family=family,case=case,passed=False,error=type(e).__name__,reason=str(e)[:300])),flush=True)
        finally:
            (directory/"meeting.wav").unlink(missing_ok=True)
            (directory/"meeting.txt").unlink(missing_ok=True)
if failures:raise SystemExit(f"{passed} passed, {failures} invalid")
