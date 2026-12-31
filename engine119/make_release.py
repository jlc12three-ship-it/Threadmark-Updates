"""Generate exact signed-baseline overlay for independently qualified changes only."""
import argparse,difflib,hashlib,json,shutil,tempfile
from pathlib import Path
from candidate import seam,independent,replace_once
p=argparse.ArgumentParser();p.add_argument('--seam',action='store_true');p.add_argument('--independent',action='store_true');args=p.parse_args()
assert args.seam or args.independent
root=Path(__file__).resolve().parent;baseline=root.parent/'release118/App'
with tempfile.TemporaryDirectory() as tmp:
    app=Path(tmp)/'App';shutil.copytree(baseline,app)
    if args.seam:seam(app)
    if args.independent:independent(app)
    for n,a,b in [
        ('release.py','VERSION = "11.8"','VERSION = "11.9"'),
        ('desktop_check.py','Threadmark 11.8 · Compare installed models','Threadmark 11.9 · Compare installed models'),
        ('desktop_check.py','Threadmark 11.8 · Local speed check','Threadmark 11.9 · Local speed check'),
        ('web/index.html','aria-label="Installed version">11.8</small>','aria-label="Installed version">11.9</small>'),
        ('web/app.js','id=appVersion>11.8</span>','id=appVersion>11.9</span>')]:
        replace_once(app/n,a,b)
    result={}
    for n in ('engine/transcription_overlap.py','engine/run.py','release.py','desktop_check.py','web/index.html','web/app.js'):
        a=(baseline/n).read_bytes();b=(app/n).read_bytes()
        if a==b:continue
        if n.endswith('.py'):compile(b,n,'exec')
        x=a.decode().splitlines(keepends=True);y=b.decode().splitlines(keepends=True)
        result[n]=dict(before=hashlib.sha256(a).hexdigest(),after=hashlib.sha256(b).hexdigest(),
                       edits=[[i,j,''.join(y[k:l])] for tag,i,j,k,l in difflib.SequenceMatcher(None,x,y,autojunk=False).get_opcodes() if tag!='equal'])
    (root/'release-changes.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf8')
    print('Qualified changes:',list(result))
