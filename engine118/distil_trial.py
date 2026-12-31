"""Research English-only distilled fallback; no modification of model cache policy."""
from pathlib import Path
import os,sys,json,hashlib
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/'engine118'),str(ROOT/'engine114'),str(ROOT/'prior/speech'),str(APP/'engine'),str(APP)]
from rapid_qa import ready
from fixtures import test_set,DIR
from measure import run
from meeting_fast import prepare
from meeting_compare import matched_score
from huggingface_hub import HfApi,snapshot_download
case=os.environ['QA_CASE']
if case.startswith('clean'):
    ref=None;loc='en_us';n=1;test_set(loc,185 if case=='clean' else 125,skip=85 if case=='clean' else 23)
else:
    ref=prepare({'hard':'ES2011a','third':'ES2007a','holdout':'ES2008a','dominant':'ES2004a'}[case],DIR,'dominant' if case=='dominant' else 'balanced');loc='meeting';n=0
ready()
args=dict(loc=loc,lang='en',n=n,model='rapid',flags=('--detail','efficient'))
old_doc,old=run('11.7 Rapid',**args)
# Use immutable public revision and allow only data/metadata, not repository code.
repo='Systran/faster-distil-whisper-small.en'
api=HfApi();info=api.model_info(repo,files_metadata=True)
assert len(info.sha)==40
wanted={'model.bin','config.json','tokenizer.json','vocabulary.json','vocabulary.txt','preprocessor_config.json'}
local=APP/'models'/'distil-research'
folder=Path(snapshot_download(repo_id=repo,revision=info.sha,local_dir=str(local),allow_patterns=list(wanted),max_workers=2))
proof={}
for file in folder.iterdir():
    if file.is_file():
        with file.open('rb') as f:proof[file.name]=[file.stat().st_size,hashlib.file_digest(f,'sha256').hexdigest()]
assert {'model.bin','config.json','tokenizer.json'}<=proof.keys()
for spec in info.siblings:
    if spec.rfilename in proof and spec.lfs:
        assert proof[spec.rfilename][1]==spec.lfs.sha256 and proof[spec.rfilename][0]==spec.size
print('DISTIL_MODEL118',json.dumps(dict(repo=repo,revision=info.sha,files=proof)),flush=True)
p=APP/'engine/rapid_backend.py';s=p.read_text(encoding='utf8')
needle='            cache=self.path.parent\n            for name in ("turbo-int8","turbo"):'
assert s.count(needle)==1
# Only the independent fallback and only English; baseline native model
# and old acceptance guard remain untouched. No model auto-download in app.
replacement='''            cache=self.path.parent
            from speech_language import current
            if current()=="en" and (cache/"distil-research"/"model.bin").is_file():
                from faster_whisper import WhisperModel
                self.fallback=WhisperModel(str(cache/"distil-research"),device="cpu",compute_type="int8",
                    cpu_threads=self.threads,local_files_only=True)
                return self.fallback
            for name in ("turbo-int8","turbo"):'''
p.write_text(s.replace(needle,replacement),encoding='utf8')
new_doc,new=run('distilled English gap reader',**args)
result=dict(case=case,old=old,new=new,exact=old_doc['segments']==new_doc['segments'])
if ref:result['speaker']=[matched_score(x,ref) for x in (old_doc,new_doc)]
print('DISTIL118',json.dumps(result),flush=True)
assert new['words']>=.95*old['words'] and new['wer']<=old['wer']+1
