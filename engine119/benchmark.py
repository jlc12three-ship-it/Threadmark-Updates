"""Actual released engine and a single experimental policy on pinned public references."""
from pathlib import Path
import os,sys,json
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/'engine119'),str(ROOT/'engine118'),str(ROOT/'engine114'),str(ROOT/'prior/speech'),str(APP/'engine'),str(APP)]
from rapid_qa import ready
from fixtures import test_set,DIR
from measure import run
from meeting_fast import prepare
from meeting_compare import matched_score
from candidate import pause,targeted
case=os.environ['QA_CASE'];policy=os.environ['QA_POLICY'];ref=None
if case.startswith('meeting'):
    ref=prepare({'meeting-hard':'ES2011a','meeting-fresh':'ES2009a'}[case],DIR,'balanced')
    loc='meeting';n=0
else:
    loc='en_us';n=1
    seconds,skip={'test180':(180,15),'test280':(280,235),'test225fresh':(225,390),'clean':(185,85),'test235fresh':(235,310),'short':(75,23)}[case]
    if case.startswith('test'):
        import inspect,fixtures
        code=inspect.getsource(test_set).replace("'dev.tsv'","'test.tsv'").replace("'audio/dev.tar.gz'","'audio/test.tar.gz'")
        exec(code,fixtures.__dict__)
        fixtures.test_set(loc,seconds,skip=skip)
    else:test_set(loc,seconds,skip=skip)
ready()
args=dict(loc=loc,lang='en',n=n,model='rapid',flags=('--detail','efficient'))
a,old=run('11.8 released Rapid',**args)
(pause if policy=='pause' else targeted)(APP)
b,new=run('11.9 candidate '+policy,**args)
result=dict(case=case,policy=policy,old=old,new=new,exact=a['segments']==b['segments'])
if ref:result['speaker']=[matched_score(x,ref) for x in (a,b)]
print('BENCH119',json.dumps(result),flush=True)
assert new['wer']<=old['wer']+1.0 and new['words']>=.97*old['words'],result
if case=='short':assert a['segments']==b['segments']
