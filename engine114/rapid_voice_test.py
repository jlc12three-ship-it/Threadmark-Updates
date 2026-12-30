"""Paired native word/speaker assignment; no recognised words may change."""
import os,sys,json,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent;APP=Path.cwd()
sys.path[:0]=[str(ROOT),str(ROOT.parent/'prior/speech'),str(APP/'engine'),str(APP)]
from rapid_qa import ready
from meeting_fixture import prepare
from meeting_compare import matched_score
from fixtures import DIR
from measure import run
import importlib.util
spec=importlib.util.spec_from_file_location("exact_candidate_overlay",ROOT/"overlay.py")
overlay=importlib.util.module_from_spec(spec);spec.loader.exec_module(overlay)
apply=overlay.apply
ready()
changes=ROOT/'rapid-voice-changes.json'
saved={APP/p:(APP/p).read_bytes() for p in json.loads(changes.read_text())}
cases={'a':['ES2007a','ES2008a'],'b':['ES2006a','ES2011a']}
for meeting in cases[os.getenv('QA_SET','a')]:
    ref=prepare(meeting,DIR,'balanced')
    with tempfile.TemporaryDirectory() as cache:
        a,base=run('Rapid baseline',loc='meeting',model='rapid',flags=('--detail','efficient'),cache=cache)
        try:
            apply(APP,changes)
            b,new=run('Rapid emitted core',loc='meeting',model='rapid',flags=('--detail','efficient'),cache=cache)
        finally:
            for path,data in saved.items():path.write_bytes(data)
        aa,bb=matched_score(a,ref),matched_score(b,ref)
        print('RAPID_VOICE',json.dumps(dict(meeting=meeting,baseline=aa,candidate=bb,wer=[base['wer'],new['wer']],speed=[base['speed'],new['speed']])),flush=True)
        assert base['wer']==new['wer']
