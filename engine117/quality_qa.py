"""Independent held-out multilingual Turbo qualification against shipped 11.6."""
from pathlib import Path
import os,sys,json
ROOT=Path(__file__).resolve().parent.parent;APP=Path.cwd()
sys.path[:0]=[str(ROOT/'engine117'),str(ROOT/'engine114'),str(ROOT/'prior/speech'),str(APP/'engine'),str(APP)]
from overlay import apply
apply(APP,ROOT/'engine117/language-release.json')
import language_policy
from fixtures import models
from fixtures import test_set
from measure import run
models()
lang,case=os.getenv('QA_CASE','ro-fresh').split('-')
loc={'ro':'ro_ro','hu':'hu_hu','sv':'sv_se'}[lang]
seconds,skip={'fresh':(125,53),'holdout':(175,119),'initial':(90,21)}[case]
test_set(loc,seconds,skip=skip)
result,m=run('11.7 multilingual Turbo',loc=loc,lang=lang,n=1,flags=('--detail','efficient'))
print('QUALITY117',json.dumps(dict(lang=lang,case=case,audio=m['seconds']*m['speed'],elapsed=m['seconds'],speed=m['speed'],wer=m['wer'],reference=m['reference'],words=m['words'],backend=result['evidence']['backend'],locale=result['evidence']['language'])),flush=True)
assert result['evidence']['language']==lang and result['evidence']['backend']=='CPU INT8'
assert m['wer']<=25 and m['words']>=.75*m['reference']
