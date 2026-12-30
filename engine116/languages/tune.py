"""Experimental language-aware native windows. Not bundled in stable Threadmark."""
import sys,os,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];APP=Path.cwd()
sys.path[:0]=[str(ROOT/'engine116'),str(ROOT/'engine114'),str(ROOT/'prior/speech'),str(APP/'engine')]
from overlay116 import apply
apply(APP,ROOT/'engine116/changes.json')
apply(APP,ROOT/'engine116/languages/changes.json')
from rapid_qa import ready
from fixtures import test_set
from measure import run
ready()
lang=os.getenv('QA_CASE','ro')
loc={'ro':'ro_ro','hu':'hu_hu','sv':'sv_se'}[lang]
test_set(loc,120,skip=53)
a,old=run('11.6 experimental language baseline',loc=loc,lang=lang,model='rapid',n=1,flags=('--detail','efficient'))
# Apply only to ephemeral QA checkout. Compare on identical sample and worker
# settings. No change to 11.6 stable or its supported language list.
p=APP/'engine/transcription_overlap.py';s=p.read_text(encoding='utf8')
for oldstr,newstr in [
    ('language not in ("en","pt","sk")','language not in ("en","pt","sk","ro","hu","sv")'),
    ('"sk":(18.,3.,True)}[language]','"sk":(18.,3.,True),"ro":(18.,3.,True),"hu":(18.,3.,True),"sv":(18.,3.,True)}[language]'),
    ('language not in ("en","sk")','language not in ("en","sk","ro","hu","sv")'),
    ('"sk":(18.,10.)}[language]','"sk":(18.,10.),"ro":(18.,10.),"hu":(18.,10.),"sv":(18.,10.)}[language]')
]:
    assert s.count(oldstr)==1,oldstr
    s=s.replace(oldstr,newstr)
p.write_text(s,encoding='utf8')
b,new=run('language-aware short context experimental',loc=loc,lang=lang,model='rapid',n=1,flags=('--detail','efficient'))
print('LANGUAGE_SHORT_CONTEXT',json.dumps(dict(lang=lang,wer=[old['wer'],new['wer']],speed=[old['speed'],new['speed']],
       seconds=[old['seconds'],new['seconds']],old=old['timings'],new=new['timings'])),flush=True)
