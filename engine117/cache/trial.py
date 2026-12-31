"""Measure exact final-phase acoustic reuse on three independent meetings."""
from pathlib import Path
import json,os,sys,hashlib
ROOT=Path(__file__).resolve().parents[2];APP=Path.cwd()
sys.path[:0]=[str(ROOT/'engine117'),str(ROOT/'engine114'),str(ROOT/'prior/speech'),str(APP/'engine'),str(APP)]
from overlay import apply
from rapid_qa import ready
from fixtures import DIR
from measure import run
from meeting_fixture import prepare
from meeting_compare import matched_score
ready()
case=os.getenv('QA_CASE','hard')
meeting,kind={'easy':('ES2004a','balanced'),'hard':('ES2011a','balanced'),'third':('ES2007a','balanced'),'dominant':('ES2004a','dominant')}[case]
ref=prepare(meeting,DIR,kind)
args=dict(loc='meeting',lang='en',n=0,model='rapid',flags=('--detail','efficient'))
old_doc,old=run('11.6 released Rapid',**args)
apply(APP,ROOT/'engine117/cache/changes.json')
new_doc,new=run('11.7 exact acoustic reuse',**args)
# Words, timecodes, punctuation, assignments and review flags must all match.
# Some baseline clustering uses randomized initialization across processes;
# exact equality is nonetheless required here before promoting the optimization.
identical=old_doc['segments']==new_doc['segments']
print('CACHE117',json.dumps(dict(case=case,elapsed=[old['seconds'],new['seconds']],speed=[old['speed'],new['speed']],wer=[old['wer'],new['wer']],timings=[old['timings'],new['timings']],speaker=[matched_score(d,ref) for d in (old_doc,new_doc)],identical=identical)),flush=True)
assert identical
assert old_doc['evidence'].get('speakerPass')==new_doc['evidence'].get('speakerPass')
