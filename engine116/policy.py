"""Same-machine published 11.5 vs integrated next candidate. No user data."""
import json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
APP=Path.cwd()
sys.path[:0]=[str(ROOT/'engine116'),str(ROOT/'engine114'),str(ROOT/'prior/speech'),str(APP/'engine')]
from rapid_qa import ready
from fixtures import DIR,test_set
from measure import run
from meeting_fixture import prepare
from meeting_compare import matched_score
from overlay116 import apply
case=os.getenv('QA_CASE','en')
ready()
# Use several different recordings; compare baseline and candidate on exact
# same immutable audio. ASR-only language cases force one voice to avoid
# conflating text recognition with multilingual speaker clustering.
if case in ('easy','hard'):
    ref=prepare({'easy':'ES2004a','hard':'ES2011a'}[case],DIR,'balanced')
    loc='meeting';lang='en';n=0
elif case=='en':
    loc='en_us';lang='en';n=0;ref=None;test_set(loc,310,skip=2)
else:
    loc={'sk':'sk_sk','pt':'pt_br','it':'it_it','fr':'fr_fr'}[case];lang=case;n=1;ref=None
    test_set(loc,165 if case in ('sk','pt') else 105,skip=87)
a,old=run('11.5 released Rapid',loc=loc,lang=lang,model='rapid',n=n,flags=('--detail','efficient'))
apply(APP,ROOT/'engine116/changes.json')
b,new=run('11.6 candidate Rapid',loc=loc,lang=lang,model='rapid',n=n,flags=('--detail','efficient'))
result=dict(case=case,seconds=[old['seconds'],new['seconds']],speed=[old['speed'],new['speed']],
    wer=[old['wer'],new['wer']],labels=[old['speakers'],new['speakers']],threads=[old['timings'].get('threads'),new['timings'].get('threads')],
    wordCounts=[old['words'],new['words']],reference=old['reference'],exact=old['digest']==new['digest'],
    oldTimings=old['timings'],newTimings=new['timings'])
if ref is not None:
    result.update(oldVoice=matched_score(a,ref),newVoice=matched_score(b,ref))
print('CANDIDATE_116',json.dumps(result),flush=True)
assert old['reference']==new['reference'] and new['wer']<=old['wer']+2
assert new['speed']>=old['speed']*.90,'Candidate slower by more than 10 percent'
if ref is not None:
    assert result['newVoice']['correct']>=result['oldVoice']['correct']-2
    assert result['newVoice']['labels']==result['oldVoice']['labels']
# Independent existing hybrid path only on the hard meeting. Investigate
# additional voices without changing production speaker-count thresholds.
if case=='hard':
    c,hybrid=run('11.6 candidate hybrid experiment',loc=loc,model='rapid',flags=('--detail','efficient','--hybrid'))
    print('WEAK_VOICE_HYBRID',json.dumps(dict(speed=hybrid['speed'],wer=hybrid['wer'],speaker=matched_score(c,ref),evidence=c['evidence'].get('hybrid'))),flush=True)
