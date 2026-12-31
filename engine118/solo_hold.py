"""Reserve speaker-model CPU only when actually running that model."""
from pathlib import Path
import os,sys,json
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/'engine118'),str(ROOT/'engine114'),str(ROOT/'prior/speech'),str(APP/'engine'),str(APP)]
from rapid_qa import ready
from fixtures import test_set,DIR
from measure import run
case=os.environ['QA_CASE'];seconds,skip={'short':(75,23),'mid':(235,35),'clean':(185,85),'long':(330,2)}[case]
test_set('en_us',seconds,skip=skip)
ready()
args=dict(loc='en_us',lang='en',n=1,model='rapid',flags=('--detail','efficient'))
a,old=run('11.7 Rapid solo · two lanes',**args)
p=APP/'engine/inference.py';s=p.read_text(encoding='utf8')
line='def thread_budget(model):'
assert s.count(line)==1
s=s.replace(line,'def thread_budget(model, *, single_speaker=False):')
line='        return 2\n    if mode == "quiet":'
assert s.count(line)==1
s=s.replace(line,'''        if single_speaker and os.getenv("THREADMARK_LANGUAGE","en")=="en":
            # A user-confirmed monologue does not start a diarisation worker.
            return 4
        return 2
    if mode == "quiet":''')
p.write_text(s,encoding='utf8')
q=APP/'engine/run.py';s=q.read_text(encoding='utf8');line='    duration = len(audio) / SAMPLE_RATE'
assert s.count(line)==1
q.write_text(s.replace(line,line+'''
    # Four logical lanes only for the qualified shorter English solo path.
    # Long jobs reserve the established smaller CPU budget.
    global THREADS
    if args.model=="rapid" and args.language=="en" and args.speakers==1 and 30<=duration<300:
        THREADS=thread_budget(args.model,single_speaker=True)
        os.environ["OMP_NUM_THREADS"]=str(THREADS)
        os.environ["OPENBLAS_NUM_THREADS"]=str(min(2,THREADS))'''),encoding='utf8')
b,new=run('English Rapid solo · four lanes',**args)
print('SOLO_HOLD118',json.dumps(dict(case=case,old=old,new=new,exact=a['segments']==b['segments'])),flush=True)
assert a['segments']==b['segments']
assert old['timings']['threads']==2 and new['timings']['threads']==(2 if case=='long' else 4)
