"""English-only pause-bounded native windows for shorter single-speaker jobs."""
from pathlib import Path
import os,sys,json
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/'engine118'),str(ROOT/'engine114'),str(ROOT/'prior/speech'),str(APP/'engine'),str(APP)]
from rapid_qa import ready
from fixtures import test_set,DIR
from measure import run
case=os.environ['QA_CASE'];seconds,skip={'dev190':(190,35),'dev245':(245,68),'test180':(180,15),'test230':(230,120),'test280':(280,235),'short':(130,43)}[case]
if case.startswith('test'):
    import inspect
    import fixtures
    code=inspect.getsource(test_set).replace("'dev.tsv'","'test.tsv'").replace("'audio/dev.tar.gz'","'audio/test.tar.gz'")
    exec(code,fixtures.__dict__)
    fixtures.test_set('en_us',seconds,skip=skip)
else:test_set('en_us',seconds,skip=skip)
ready()
args=dict(loc='en_us',lang='en',n=1,model='rapid',flags=('--detail','efficient'))
a,old=run('11.7 Rapid fixed windows',**args)
p=APP/'engine/transcription_overlap.py';s=p.read_text(encoding='utf8')
line='def pause_plan(audio,start,end,speech,activity):'
assert s.count(line)==1
s=s.replace(line,'def pause_plan(audio,start,end,speech,activity,*,solo=False):')
line='    if language not in ("en","sk") or (language=="en" and end-start<300) or not activity or not isinstance(audio,(np.ndarray,AudioBlocks)):'
assert s.count(line)==1
s=s.replace(line,'''    short_solo=language=="en" and solo and 180<=end-start<300
    if language not in ("en","sk") or (language=="en" and end-start<300 and not short_solo) or not activity or not isinstance(audio,(np.ndarray,AudioBlocks)):''')
line='    width,target={"en":(20.,13.),"sk":(18.,10.)}[language]'
assert s.count(line)==1
s=s.replace(line,line+'\n    if short_solo:width,target=28.,22.')
line='    if not gaps:\n        return None\n    result=[]'
assert s.count(line)==1
s=s.replace(line,'    if not gaps or (short_solo and len(gaps)<3):\n        return None\n    result=[]')
# Require a majority of truly non-overlapping quiet cuts; otherwise leave
# the original fixed schedule. Same acoustic gating, no word/time guesses.
line='        start=stop if safe else stop-3.\n    return result'
assert s.count(line)==1
s=s.replace(line,'''        start=stop if safe else stop-3.
    if short_solo and (len(result)<2 or sum(abs(b-c)<.001 for (_,b,_),(c,_,_) in zip(result,result[1:]))<.7*(len(result)-1)):
        return None
    return result''')
p.write_text(s,encoding='utf8')
q=APP/'engine/run.py';s=q.read_text(encoding='utf8');line='    schedule=pause_plan(source,0,duration,speech,activity) if native else None'
assert s.count(line)==1
q.write_text(s.replace(line,'    schedule=pause_plan(source,0,duration,speech,activity,solo=args.speakers==1) if native else None'),encoding='utf8')
b,new=run('English Rapid qualified pause cuts',**args)
print('PAUSE_HOLD118',json.dumps(dict(case=case,old=old,new=new,exact=a['segments']==b['segments'])),flush=True)
assert new['wer']<=old['wer']+1 and new['words']>=.97*old['words']
if case=='short':assert a['segments']==b['segments']
