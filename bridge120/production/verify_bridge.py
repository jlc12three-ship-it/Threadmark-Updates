"""Use actual 11.4 Windows runtime to verify exact 12.0 recovery package."""
import os,sys,subprocess,zipfile,json,hashlib,urllib.request,shutil,tempfile
from pathlib import Path
from compose import compose
ROOT=Path.cwd()
assert os.name=='nt' and os.getenv('GITHUB_ACTIONS')=='true'
out=ROOT/'bridge-out';archive,old,final=compose(out,[])
# The approved 11.4 delta carries the complete exact original payload table.
url='https://github.com/jlc12three-ship-it/Threadmark-Updates/releases/download/v11.4/Threadmark-11.4-Setup.exe'
setup=ROOT/'old.exe'
with urllib.request.urlopen(url+'.sha256',timeout=60) as r:expected=r.read(1000).decode().split()[0]
assert len(expected)==64
with urllib.request.urlopen(url,timeout=180) as r,setup.open('wb') as f:shutil.copyfileobj(r,f)
with setup.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==expected
with zipfile.ZipFile(setup) as z:
    inv=json.loads(z.read('inventory.json'));assert {x['path'][4:]:(x['size'],x['sha256']) for x in inv['files'] if x['path'].startswith('App/')}==old
    assert set(n for n in z.namelist() if n.startswith('App/'))=={'App/'+n for n in old}
    z.extractall(ROOT/'baseline-114')
base=ROOT/'baseline-114/App';dest=ROOT/'verified120';setup.unlink()
script='''from pathlib import Path
import sys
from desktop_updates import probe
from update_package import materialise
materialise(Path.cwd(),Path(sys.argv[1]),Path(sys.argv[2]),'11.4','12.0',probe)
print('PASS actual 11.4 reader and 12.0 offline startup probe')
'''
subprocess.run([base/'runtime/python.exe','-B','-X','utf8','-c',script,str(archive),str(dest)],cwd=base,timeout=360,check=True)
for name,(size,sha) in final.items():
    p=dest/name;assert p.stat().st_size==size
    with p.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==sha,name
assert set(p.relative_to(dest).as_posix() for p in dest.rglob('*') if p.is_file())==set(final)
print('PASS direct bridge is byte-for-byte the already released 12.0 payload; no user data touched',flush=True)
