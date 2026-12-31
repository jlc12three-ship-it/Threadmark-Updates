"""Measure anchored independent Turbo gap repair and greedy-only full fallback."""
from pathlib import Path
import json,os,sys,shutil
ROOT=Path(__file__).resolve().parents[2];APP=Path.cwd()
sys.path[:0]=[str(ROOT/'engine114'),str(ROOT/'prior/speech'),str(APP/'engine'),str(APP),str(Path(__file__).parent)]
from rapid_qa import ready
from fixtures import test_set,DIR
from measure import run
from meeting_fixture import prepare
from meeting_compare import matched_score
ready()
case=os.getenv('QA_CASE','hard')
if case in ('hard','third'):
    ref=prepare({'hard':'ES2011a','third':'ES2007a'}[case],DIR,'balanced');loc='meeting';lang='en';n=0
else:
    ref=None;loc='fr_fr';lang='fr';n=1;test_set(loc,150,skip=43)
args=dict(loc=loc,lang=lang,n=n,model='rapid',flags=('--detail','efficient'))
old_doc,old=run('11.6 stable Rapid',**args)
p=APP/'engine/rapid_backend.py';s=p.read_text(encoding='utf8')
r=APP/'engine/run.py';rs=r.read_text(encoding='utf8')
shutil.copyfile(Path(__file__).with_name('anchor_gap.py'),APP/'engine/anchor_gap.py')
line='        x=audio[round(start*RATE):round(stop*RATE)]'
assert s.count(line)==1
new='''        from anchor_gap import anchored_fill
        self.anchor_attempts=getattr(self,"anchor_attempts",0)+1
        try:
            repaired=anchored_fill(audio,start,stop,words,gaps,live,lambda clip:self.alternate(clip,current(),allow_native=False,hotwords=hotwords or None),lexical,speech_gaps)
        except (AlignmentError,RuntimeError,MemoryError,ValueError,OSError):
            repaired=None
        if repaired is not None:
            self.anchor_accepts=getattr(self,"anchor_accepts",0)+1
            return repaired
'''
p.write_text(s.replace(line,new+line),encoding='utf8')
line2='"fallback_windows","gap_checks"'
assert rs.count(line2)==1
r.write_text(rs.replace(line2,line2+',"anchor_attempts","anchor_accepts"'),encoding='utf8')
new_doc,new=run('anchored selective experiment',**args)
# Separate experiment: the full-window recovery uses greedy beam 1 ONLY
# for missed-speech retries. Alignment and normal Turbo remain beam 3.
line3='beam_size=3,hotwords=opts.get("hotwords")'
line4='self.alternate(x,current(),hotwords=hotwords or None)'
assert s.count(line3)==s.count(line4)==1
p.write_text(s.replace(line3,'beam_size=opts.get("gap_beam",3),hotwords=opts.get("hotwords")').replace(line4,'self.alternate(x,current(),hotwords=hotwords or None,gap_beam=1)'),encoding='utf8')
r.write_text(rs,encoding='utf8')
greedy_doc,greedy=run('greedy full gap experiment',**args)
row=dict(case=case,elapsed=[x['seconds'] for x in (old,new,greedy)],speed=[x['speed'] for x in (old,new,greedy)],wer=[x['wer'] for x in (old,new,greedy)],timings=[x['timings'] for x in (old,new,greedy)])
if ref is not None:row['speaker']=[matched_score(d,ref) for d in (old_doc,new_doc,greedy_doc)]
print('GAP117',json.dumps(row),flush=True)
