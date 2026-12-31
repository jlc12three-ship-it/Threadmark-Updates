"""Swedish qualification: prior failed sample + two independent held-out sets."""
from pathlib import Path
import os,sys,json
ROOT=Path(__file__).resolve().parent.parent;APP=Path.cwd()
sys.path[:0]=[str(ROOT/'engine117'),str(ROOT/'engine114'),str(ROOT/'prior/speech'),str(APP/'engine'),str(APP)]
from overlay import apply
apply(APP,ROOT/'engine117/swedish.json')
from rapid_qa import ready
from fixtures import test_set
from measure import run
ready()
case=os.getenv('QA_CASE','fresh')
seconds,skip={'initial':(90,21),'fresh':(125,53),'holdout':(175,119)}[case]
test_set('sv_se',seconds,skip=skip)
args=dict(loc='sv_se',lang='sv',n=1,flags=('--detail','efficient'))
turbo,t=run('11.6 Swedish experimental Turbo',**args)
before,a=run('11.6 Swedish experimental Rapid',model='rapid',**args)
apply(APP,ROOT/'engine117/sv-context.json')
after,b=run('11.7 Swedish tuned Rapid',model='rapid',**args)
print('SWEDISH_117',json.dumps(dict(case=case,seconds=[t['seconds'],a['seconds'],b['seconds']],speed=[t['speed'],a['speed'],b['speed']],wer=[t['wer'],a['wer'],b['wer']],ref=b['reference'],counts=[t['words'],a['words'],b['words']],before=a['timings'],after=b['timings'])),flush=True)
assert after['evidence']['language']=='sv' and after['evidence']['backend']=='CPU Rapid TDT'
assert b['wer']<=25 and b['wer']<=a['wer']+2 and b['speed']>=.90*a['speed']
assert t['wer']<30 and b['words']>=.8*b['reference']
