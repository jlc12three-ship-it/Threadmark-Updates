from pathlib import Path
import sys,os,subprocess
APP=Path.cwd()
sys.path.insert(0,str(APP/'engine'))
from speech_language import LANGUAGES,validate,replies,configure
models=['base.en','small.en','small','turbo','turbo-int8','rapid','large-v3','large-v3-int8']
approved=['turbo','turbo-int8','large-v3','large-v3-int8']
assert len(LANGUAGES)==13
expected={}
for lang in LANGUAGES:
    expected[lang]={}
    for model in models:
        valid=lang=='en' or (lang in ('ro','hu','sv') and model in approved) or (lang not in ('en','ro','hu','sv') and (model in approved or model=='rapid' or lang=='it' and model=='small'))
        try:
            assert validate(lang,model)==lang
        except ValueError:
            assert not valid,(lang,model)
        else:
            assert valid,(lang,model)
        expected[lang][model]=valid
    configure(lang,'turbo')
    assert replies({'yes'}),lang
os.environ.pop('THREADMARK_LANGUAGE',None)
# Browser model predicate must be identical to the backend across all options.
js=(APP/'web/app.js').read_text(encoding='utf8')
import json
predicate=js[js.index('function supportsSpeech('):js.index('const modelNames')]
script=predicate+'\nconst expected='+json.dumps(expected)+';\nfor (const [lang,models] of Object.entries(expected)) { if (!speechLanguages[lang]) throw Error(lang); for (const [m,ok] of Object.entries(models)) if (supportsSpeech(m,lang)!==ok) throw Error(lang+":"+m); } console.log("PASS model policy 104 combinations");'
subprocess.run(['node','-e',script],check=True)
subprocess.run(['node','--check',str(APP/'web/app.js')],check=True)
print('PASS thirteen languages, explicit model validation and short-reply dictionary',flush=True)
