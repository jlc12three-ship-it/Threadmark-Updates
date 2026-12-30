"""Isolated language qualification; not included in the 11.6 release."""
import sys,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];APP=Path.cwd()
sys.path[:0]=[str(ROOT/'engine116'),str(ROOT/'engine114'),str(ROOT/'prior/speech'),str(APP/'engine')]
from overlay116 import apply
apply(APP,ROOT/'engine116/changes.json')
apply(APP,ROOT/'engine116/languages/changes.json')
from rapid_qa import ready,compare
from speech_language import LANGUAGES,validate,replies
from formats import load_transcript
assert set(LANGUAGES)>={'ro','hu','sv'}
ready()
tests=[('ro_ro','ro'),('hu_hu','hu'),('sv_se','sv')]
failures=[]
for loc,lang in tests:
    assert validate(lang,'rapid')==validate(lang,'turbo')==lang
    os.environ['THREADMARK_LANGUAGE']=lang
    assert replies(set()) and len(replies(set()))>=15
    try:
        result=compare(loc,lang,90,skip=21,n=1)
        print('LANGUAGE_CANDIDATE',lang,result,flush=True)
    except Exception as exc:
        failures.append(lang)
        print('LANGUAGE_GATE_FAILED',lang,type(exc).__name__,flush=True)
assert not failures,failures
