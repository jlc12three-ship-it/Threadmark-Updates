"""Keep native Rapid at two lanes but measure independent Turbo fallback lanes."""
from pathlib import Path
import os,sys,json
ROOT=Path(__file__).resolve().parents[2];APP=Path.cwd()
sys.path[:0]=[str(ROOT/'engine117'),str(ROOT/'engine114'),str(ROOT/'prior/speech'),str(APP/'engine'),str(APP)]
from rapid_qa import ready
from fixtures import test_set,DIR
from measure import run
from meeting_fixture import prepare
from meeting_compare import matched_score
ready()
case=os.getenv('QA_CASE','hard')
if case in ('hard','third','dominant'):
    meeting,kind={'hard':('ES2011a','balanced'),'third':('ES2007a','balanced'),'dominant':('ES2004a','dominant')}[case]
    ref=prepare(meeting,DIR,kind);loc='meeting';lang='en';n=0
else:
    ref=None;loc='sk_sk';lang='sk';n=1;test_set(loc,175,skip=119)
args=dict(loc=loc,lang=lang,n=n,model='rapid',flags=('--detail','efficient'))
old_doc,old=run('11.6 stable Rapid',**args)
p=APP/'engine/rapid_backend.py';s=p.read_text(encoding='utf8')
line='                        self.fallback=WhisperModel(str(folder),device="cpu",compute_type="int8",\n                            cpu_threads=self.threads,local_files_only=True)'
assert s.count(line)==1
replacement='''                        from inference import _logical_cpus
                        import os
                        lanes = 4 if (self.threads==2 and _logical_cpus()==4
                            and os.getenv("THREADMARK_CPU_MODE","balanced")=="balanced"
                            and os.getenv("THREADMARK_LANGUAGE","en") in ("en","sk")) else self.threads
                        self.fallback=WhisperModel(str(folder),device="cpu",compute_type="int8",
                            cpu_threads=lanes,local_files_only=True)'''
p.write_text(s.replace(line,replacement),encoding='utf8')
new_doc,new=run('isolated four-lane independent fallback',**args)
d=dict(case=case,elapsed=[old['seconds'],new['seconds']],speed=[old['speed'],new['speed']],wer=[old['wer'],new['wer']],timings=[old['timings'],new['timings']],identical=old_doc['segments']==new_doc['segments'])
if ref:d['speaker']=[matched_score(x,ref) for x in (old_doc,new_doc)]
print('FALLBACK117',json.dumps(d),flush=True)
assert d['identical']
