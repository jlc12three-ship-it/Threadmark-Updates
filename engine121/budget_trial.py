"""Measure theoretically addressable errors under a fixed decode-time budget.
Oracle correction is an optimistic error-coverage bound, NOT measured ASR WER.
"""
from pathlib import Path
import sys,json,os
from collections import Counter
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/p) for p in ("engine121","engine120","engine119","engine118","engine114","prior/speech")]+[str(APP/"engine"),str(APP)]
from fixtures import DIR
from measure import run,edits,tokens
from meeting_fast import prepare
from rapid_qa import ready
from scoring import reference_rows,hypothesis_rows
from verify_budget import plan
from error_events import edit_events
import maptask
ready()
cases=[("AMI-"+name,lambda n=name:prepare(n,DIR,"balanced")) for name in ("ES2004a","ES2011a","ES2009a")]
if os.getenv("QA_CASE")=="maptask":
    cases=[("MapTask-"+case[0],lambda c=case:maptask.prepare(c,DIR,APP/"models"/"fixture-lab")) for case in maptask.DEV]
failures=0
for name,prep in cases:
    try:ref=prep()
    except Exception as e:
        print("BUDGET121_FAILURE",name,type(e).__name__,str(e)[:250],flush=True);failures+=1;continue
    doc,base=run("12.0",loc="meeting",lang="en",n=0,model="rapid",flags=("--detail","efficient"))
    plans={(mode,fraction):plan(doc,fraction,mode) for mode in ("confidence","overlap","uniform","combined") for fraction in (.1,.2,.3)}
    r=reference_rows(ref);h=hypothesis_rows(doc);events=edit_events(r,h);N=len(r)
    assert len(events)==edits([x[0] for x in r],[x[0] for x in h])
    rows=[]
    for (mode,fraction),p in plans.items():
        selected=Counter(t for t,time in events if any(a<=time<b for a,b in p["core"]))
        count=sum(selected.values())
        rows.append(dict(mode=mode,budget=fraction,coreSeconds=p["coreSeconds"],decodeSeconds=p["decodeSeconds"],coveredErrors=count,
            coveredByType=dict(selected),totalErrors=len(events),reference=N,optimisticResidualWER=round(100*(len(events)-count)/N,2)))
    print("BUDGET121",json.dumps(dict(case=name,baseline=base,events=len(events),reference=N,plans=rows,scope="oracle error coverage, not actual corrected WER")),flush=True)

if failures:raise SystemExit(f"{failures} invalid fixture(s)")
