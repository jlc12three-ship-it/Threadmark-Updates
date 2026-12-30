"""Public labeled FLEURS evaluation; only aggregate metrics leave the test runner."""
import os,sys
from pathlib import Path
from itertools import chain
sys.path[:0]=[str(Path.cwd()),str(Path.cwd()/'engine'),str(Path(__file__).resolve().parents[1]/'prior/speech')]
from fixtures import test_set, models
from measure import run
from speech_language import LANGUAGES,validate,MULTILINGUAL,SMALL_LANGUAGES,replies
from workspace import settings
import numpy as np
from unittest.mock import patch
def reject(fn):
    try:fn()
    except ValueError:return
    raise AssertionError("Invalid request accepted")
assert set(LANGUAGES)=={'en','it','sk','es','fr','de','pt'}
for lang in LANGUAGES:
    for model in chain(MULTILINGUAL,['base.en','small.en']):
        allowed=lang=='en' or (model in MULTILINGUAL and (model!='small' or lang in SMALL_LANGUAGES))
        if allowed:
            assert settings(model,0,lang)['language']==lang
        else:
            reject(lambda:settings(model,0,lang))
for bad in ('sl','xx','en ','','pt-BR',None,[]):
    reject(lambda:validate(bad,'turbo'))
for lang,expected in [('it','sì'),('sk','áno'),('es','sí'),('fr','oui'),('de','ja'),('pt','sim')]:
    with patch.dict(os.environ,THREADMARK_LANGUAGE=lang):
        assert expected in replies({'yes'})
        assert 'yes' not in replies({'yes'})
# All supported non-English profiles retain Unicode basic PDF glyphs.
from pdf_export import _encode
for sentence in ("L’été à Noël, François et cœur.","¿Qué pasó? ¡Sí!","Grüße, zwölf Jahre.","João, coração e ação.","Ľúbim čučoriedky."):
    assert _encode(sentence)
print('PASS source language, model gates and accented export',flush=True)
models()
cases=[('es','es_419'),('fr','fr_fr'),('de','de_de'),('pt','pt_br'),('it','it_it'),('sk','sk_sk')]
if __name__=='__main__':
    for code,loc in cases:
        test_set(loc,78,skip=11)
        doc,row=run('11.4 language candidate',loc=loc,lang=code,flags=('--detail','efficient'))
        assert doc['evidence']['language']==code
        assert row['wer']<=25 and row['words']>=.85*row['reference'],row
        print('PASS held-out original-language recording',code,flush=True)
