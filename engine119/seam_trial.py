"""Test Thorough-only bounded native suggestions; no original content changes."""
from pathlib import Path
import os,sys,json
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/'engine119'),str(ROOT/'engine118'),str(ROOT/'engine114'),str(ROOT/'prior/speech'),str(APP/'engine'),str(APP)]
from rapid_qa import ready
from fixtures import test_set,DIR
from measure import run,tokens,edits
from meeting_fast import prepare
from candidate import seam
case=os.environ['QA_CASE'];ref=None
if case=="meeting":
    ref=prepare("ES2009a",DIR,"balanced");loc="meeting";n=0;lang="en";detail="efficient"
else:
    loc="it_it" if case=="italian" else "en_us";lang="it" if case=="italian" else "en";n=1
    seconds,skip={"clean":(185,85),"fresh":(235,310),"efficient":(90,42),"italian":(65,33)}[case]
    detail="efficient"
    if case=="fresh":
        import inspect,fixtures
        code=inspect.getsource(test_set).replace("'dev.tsv'","'test.tsv'").replace("'audio/dev.tar.gz'","'audio/test.tar.gz'")
        exec(code,fixtures.__dict__);fixtures.test_set(loc,seconds,skip=skip)
    else:test_set(loc,seconds,skip=skip)
ready()
args=dict(loc=loc,lang=lang,n=n,model="rapid",flags=("--detail",detail))
a,old=run("11.8 Rapid "+detail,**args)
seam(APP)
b,new=run("11.9 bounded confidence review",**args)
def words(d):return [w for s in d['segments'] for w in s['words']]
aw,bw=words(a),words(b)
def row(w):return (w['text'],w['start'],w['end'],w['probability'])
assert list(map(row,aw))==list(map(row,bw))
assert [s['speaker'] for s in a['segments']]==[s['speaker'] for s in b['segments']]
baseline=[tokens(w['text']) for w in bw];flat=lambda x:[t for row in x for t in row]
reference=tokens((DIR/(loc+'.txt')).read_text(encoding='utf8'))
baseerr=edits(reference,flat(baseline));positive=negative=neutral=0
for i,w in enumerate(bw):
    if not w.get('alternative') or w.get('alternative')==aw[i].get('alternative'):continue
    modified=list(baseline);modified[i]=tokens(w['alternative'])
    delta=edits(reference,flat(modified))-baseerr
    positive+=delta<0;negative+=delta>0;neutral+=delta==0
r=dict(case=case,old=old,new=new,primary_exact=True,positive=positive,negative=negative,neutral=neutral)
print('SEAM119',json.dumps(r),flush=True)
assert new['wer']==old['wer'] and new['words']==old['words']
if case=="italian":assert a["segments"]==b["segments"] and "seam_comparisons" not in new["timings"]
else:assert new["timings"]["seam_comparisons"]>=new["timings"]["seam_agreements"]+new["timings"]["seam_conflicts"] and new["timings"]["native_windows"]==old["timings"]["native_windows"]
