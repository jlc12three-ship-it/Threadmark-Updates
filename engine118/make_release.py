"""Prepare exact release overlay, retaining only independently qualified candidates."""
import argparse,hashlib,difflib,json
from pathlib import Path
from deep_patch import candidate
p=argparse.ArgumentParser()
p.add_argument('--deep',action='store_true')
p.add_argument('--solo',action='store_true')
p.add_argument('--pause',action='store_true')
args=p.parse_args()
assert args.deep or args.solo or args.pause
root=Path(__file__).resolve().parent;app=root.parent/'release117/App'
raw={};changed={}
def populate(n):
    if n not in raw:raw[n]=(app/n).read_bytes();changed[n]=raw[n].decode()
def rep(n,a,b):
    populate(n);assert changed[n].count(a)==1,(n,a)
    changed[n]=changed[n].replace(a,b)
if args.deep:
    n='engine/overlap_review.py';populate(n);changed[n]=candidate(app/n)
if args.solo:
    n='engine/inference.py'
    rep(n,'def thread_budget(model):','def thread_budget(model, *, single_speaker=False):')
    rep(n,'        return 2\n    if mode == "quiet":','''        if single_speaker and os.getenv("THREADMARK_LANGUAGE","en")=="en":
            # A user-confirmed monologue does not start a diarisation worker.
            return 4
        return 2
    if mode == "quiet":''')
    n='engine/run.py';line='    duration = len(audio) / SAMPLE_RATE'
    rep(n,line,line+'''
    # Four logical lanes only for the qualified shorter English solo path.
    # Long jobs reserve the established smaller CPU budget.
    global THREADS
    if args.model=="rapid" and args.language=="en" and args.speakers==1 and 30<=duration<300:
        THREADS=thread_budget(args.model,single_speaker=True)
        os.environ["OMP_NUM_THREADS"]=str(THREADS)
        os.environ["OPENBLAS_NUM_THREADS"]=str(min(2,THREADS))''')
if args.pause:
    n='engine/transcription_overlap.py'
    rep(n,'def pause_plan(audio,start,end,speech,activity):','def pause_plan(audio,start,end,speech,activity,*,solo=False):')
    rep(n,'    if language not in ("en","sk") or (language=="en" and end-start<300) or not activity or not isinstance(audio,(np.ndarray,AudioBlocks)):','''    short_solo=language=="en" and solo and 180<=end-start<300
    if language not in ("en","sk") or (language=="en" and end-start<300 and not short_solo) or not activity or not isinstance(audio,(np.ndarray,AudioBlocks)):''')
    line='    width,target={"en":(20.,13.),"sk":(18.,10.)}[language]'
    rep(n,line,line+'\n    if short_solo:width,target=28.,22.')
    rep(n,'    if not gaps:\n        return None\n    result=[]','    if not gaps or (short_solo and len(gaps)<3):\n        return None\n    result=[]')
    rep(n,'        start=stop if safe else stop-3.\n    return result','''        start=stop if safe else stop-3.
    if short_solo and (len(result)<2 or sum(abs(b-c)<.001 for (_,b,_),(c,_,_) in zip(result,result[1:]))<.7*(len(result)-1)):
        return None
    return result''')
    rep('engine/run.py','    schedule=pause_plan(source,0,duration,speech,activity) if native else None','    schedule=pause_plan(source,0,duration,speech,activity,solo=args.speakers==1) if native else None')
rep('release.py','VERSION = "11.7"','VERSION = "11.8"')
rep('desktop_check.py','Threadmark 11.7 · Compare installed models','Threadmark 11.8 · Compare installed models')
rep('desktop_check.py','Threadmark 11.7 · Local speed check','Threadmark 11.8 · Local speed check')
rep('web/index.html','aria-label="Installed version">11.7</small>','aria-label="Installed version">11.8</small>')
rep('web/app.js','id=appVersion>11.7</span>','id=appVersion>11.8</span>')
def sha(x):return hashlib.sha256(x).hexdigest()
result={}
for n,s in changed.items():
    if n.endswith('.py'):compile(s,n,'exec')
    a=raw[n].decode().splitlines(keepends=True);b=s.splitlines(keepends=True)
    result[n]=dict(before=sha(raw[n]),after=sha(s.encode()),edits=[[i,j,''.join(b[m:t])] for tag,i,j,m,t in difflib.SequenceMatcher(None,a,b,autojunk=False).get_opcodes() if tag!='equal'])
(root/'release-changes.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
print('Release overlay:',list(result))
