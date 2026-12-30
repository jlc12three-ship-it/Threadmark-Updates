"""Paired full-worker test for a balanced four-core native CPU budget."""
import os,sys,json,importlib.util
from pathlib import Path
ROOT=Path(__file__).resolve().parent;APP=Path.cwd()
sys.path[:0]=[str(ROOT),str(APP/'engine'),str(APP),str(ROOT.parent/'prior/speech')]
from rapid_qa import ready
from fixtures import DIR,test_set
from measure import run
from meeting_fixture import prepare
from meeting_compare import matched_score
from inference import _logical_cpus
spe=importlib.util.spec_from_file_location('exact_overlay',ROOT/'overlay.py')
ov=importlib.util.module_from_spec(spe);spe.loader.exec_module(ov)
ready()
assert _logical_cpus()==4,'Expected four-core runner'
patch_file=APP/'engine/inference.py';saved=patch_file.read_bytes()
case=os.getenv('QA_CASE','meeting')
if case=='meeting':
    ref=prepare('ES2008a',DIR,'balanced');loc='meeting';lang='en'
else:
    loc='sk_sk';lang='sk';ref=None;test_set(loc,180,skip=77)
a,base=run('Rapid 4 threads',loc=loc,lang=lang,model='rapid',flags=('--detail','efficient'))
try:
    ov.apply(APP,ROOT/'threads-integrated-changes.json')
    b,trial=run('Rapid 2 threads',loc=loc,lang=lang,model='rapid',flags=('--detail','efficient'))
finally:patch_file.write_bytes(saved)
metrics=dict(case=case,baseline=base['speed'],candidate=trial['speed'],wer=[base['wer'],trial['wer']],
    exact=base['digest']==trial['digest'],threads=[base['timings']['threads'],trial['timings']['threads']])
if ref:metrics.update(baselineVoice=matched_score(a,ref),candidateVoice=matched_score(b,ref))
print('THREADS_INTEGRATED',json.dumps(metrics),flush=True)
assert metrics['threads']==[4,2] and abs(base['wer']-trial['wer'])<1.5
