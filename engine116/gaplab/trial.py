"""A/B experiment: compare the candidate with targeted native gap recovery.
Uses only public QA recordings. Never applied to the stable channel."""
from pathlib import Path
import sys,os,json,shutil
ROOT=Path(__file__).resolve().parents[2];APP=Path.cwd()
sys.path[:0]=[str(ROOT/'engine116'),str(ROOT/'engine114'),str(ROOT/'prior/speech'),str(APP/'engine'),str(Path(__file__).parent)]
from rapid_qa import ready
from fixtures import test_set,DIR
from measure import run
from meeting_fixture import prepare
from meeting_compare import matched_score
from overlay116 import apply
ready()
apply(APP,ROOT/'engine116/changes.json')
case=os.getenv('QA_CASE','hard')
if case=='hard':
    ref=prepare('ES2011a',DIR,'balanced');loc='meeting';lang='en';n=0
else:
    ref=None;loc='pt_br';lang='pt';n=1;test_set(loc,176,skip=87)
base,old=run('11.6-candidate base',loc=loc,lang=lang,model='rapid',n=n,flags=('--detail','efficient'))
# Isolate experiment to this disposable runner. Inject only after baseline.
shutil.copyfile(Path(__file__).with_name('repair.py'),APP/'engine/gaplab_repair.py')
p=APP/'engine/rapid_backend.py';s=p.read_text(encoding='utf8')
old_line='        x=audio[round(start*RATE):round(stop*RATE)]'
assert s.count(old_line)==1
s=s.replace(old_line,'''        from gaplab_repair import recover
        self.targeted_attempts=getattr(self,"targeted_attempts",0)+1
        try:
            repair=recover(audio,start,stop,words,gaps,live,self._read,lexical,speech_gaps)
        except (AlignmentError,RuntimeError,MemoryError,ValueError,OSError):
            repair=None
        if repair is not None:
            self.targeted_hits=getattr(self,"targeted_hits",0)+1
            return repair
'''+old_line)
p.write_text(s,encoding='utf8')
p=APP/'engine/run.py';s=p.read_text(encoding='utf8')
old_line='"fallback_windows","gap_checks"'
assert s.count(old_line)==1
p.write_text(s.replace(old_line,old_line+',"targeted_attempts","targeted_hits"'),encoding='utf8')
experiment,new=run('targeted-native experiment',loc=loc,lang=lang,model='rapid',n=n,flags=('--detail','efficient'))
row=dict(case=case,speed=[old['speed'],new['speed']],wer=[old['wer'],new['wer']],
         seconds=[old['seconds'],new['seconds']],before=old['timings'],after=new['timings'])
if ref is not None:row.update(voices=[matched_score(base,ref),matched_score(experiment,ref)])
print('TARGETED_GAP_LAB',json.dumps(row),flush=True)
