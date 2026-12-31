"""Engine profiling from immutable 11.8. No transcript text or audio in logs."""
from pathlib import Path
import os,sys,json
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/'engine119'),str(ROOT/'engine118'),str(ROOT/'engine114'),str(ROOT/'prior/speech'),str(APP/'engine'),str(APP)]
from rapid_qa import ready
from fixtures import test_set,DIR
from measure import run
case=os.environ.get('QA_CASE','clean')
test_set('en_us',185 if case=='clean' else 240,skip=85 if case=='clean' else 135)
ready()
p=APP/'engine/rapid_backend.py';s=p.read_text(encoding='utf8')
s=s.replace('    def _read(self,samples):','    @profile("native")\n    def _read(self,samples):').replace('    def _shorter(self,samples):','    @profile("shorter")\n    def _shorter(self,samples):').replace('    def alternate(self,samples,language,*,allow_native=True,**opts):','    @profile("alternate")\n    def alternate(self,samples,language,*,allow_native=True,**opts):')
hook='class RapidModel:'
code='''import functools,time,json
def profile(label):
    def deco(fn):
        @functools.wraps(fn)
        def call(self,samples,*args,**kwargs):
            t=time.monotonic();reason=None
            try:return fn(self,samples,*args,**kwargs)
            except AlignmentError as e:
                reason=str(e);raise
            finally:
                print("PROFILE119",json.dumps(dict(label=label,seconds=round(time.monotonic()-t,3),audio=round(len(samples)/RATE,3),reason=reason)),flush=True)
        return call
    return deco

'''
p.write_text(s.replace(hook,code+hook),encoding='utf8')
# Worker writes profiling to a temporary aggregate file instead of stdout
# because the normal CLI uses JSON lines on its standard output.
s=p.read_text()
s=s.replace('print("PROFILE119",json.dumps(dict(label=label,seconds=round(time.monotonic()-t,3),audio=round(len(samples)/RATE,3),reason=reason)),flush=True)',
'''with open(os.environ["THREADMARK_PROFILE119"],"a",encoding="utf8") as f:
                    f.write(json.dumps(dict(label=label,seconds=round(time.monotonic()-t,3),audio=round(len(samples)/RATE,3),reason=reason))+"\\n")''').replace('import functools,time,json','import functools,time,json,os')
p.write_text(s)
profile=APP.parent.parent/'profile119.jsonl';os.environ['THREADMARK_PROFILE119']=str(profile)
doc,result=run('11.8 profiling',loc='en_us',lang='en',n=1,model='rapid',flags=('--detail','efficient'))
for line in profile.read_text().splitlines():print('PROFILE119',line,flush=True)
