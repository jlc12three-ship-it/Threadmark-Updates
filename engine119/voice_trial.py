"""Held-out real overlapping English meetings. Reference only scores final outputs."""
import os,sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/'engine119'),str(ROOT/'engine118'),str(ROOT/'engine114'),str(ROOT/'prior/speech'),str(APP/'engine'),str(APP)]
from rapid_qa import ready
from fixtures import DIR
from measure import run
from meeting_fast import prepare
from meeting_compare import matched_score
from candidate import brief
case=os.environ['QA_CASE'];meeting,kind={'easy':('ES2004a','balanced'),'hard':('ES2011a','balanced'),'fresh':('ES2009a','balanced'),'dominant':('ES2004a','dominant')}[case]
ref=prepare(meeting,DIR,kind)
ready()
args=dict(loc='meeting',lang='en',n=0,model='rapid',flags=('--detail','efficient'))
a,old=run('11.8 actual English Rapid',**args)
brief(APP)
b,new=run('English duration-matched local voice calibration',**args)
sa,sb=matched_score(a,ref),matched_score(b,ref)
def flat(doc):return [(w['text'],w['start'],w['end']) for s in doc['segments'] for w in s['words']]
result=dict(case=case,old=old,new=new,baseline=sa,candidate=sb,preserved=flat(a)==flat(b),calibration=b['evidence'].get('briefCalibration'))
print('VOICE119',json.dumps(result),flush=True)
assert flat(a)==flat(b) and new['wer']==old['wer']
assert sb['correct']>=sa['correct'] and sb['labels']==sa['labels']
