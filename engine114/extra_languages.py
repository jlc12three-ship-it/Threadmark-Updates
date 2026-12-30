import os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent;APP=Path.cwd()
sys.path[:0]=[str(ROOT),str(APP/'engine'),str(APP),str(ROOT.parent/'prior/speech')]
from rapid_qa import ready,compare
from speech_language import LANGUAGES
from formats import load_transcript,export_transcript
assert set(LANGUAGES)=={'en','it','sk','es','fr','de','pt','pl','cs','nl'}
ready()
for loc,lang in [('pl_pl','pl'),('cs_cz','cs'),('nl_nl','nl')]:
    compare(loc,lang,90,11,n=1)
print('PASS Polish, Czech and Dutch recognition with two backends',flush=True)
