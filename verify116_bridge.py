import hashlib,json,os,sys,time
from pathlib import Path
from zipfile import ZipFile
app=Path.cwd()
sys.path.insert(0,str(app))
from update_package import materialise,manifest,digest
from desktop_updates import probe
repo=app.parents[1]
archive=repo/'Threadmark-12.0-Update-from-11.6.zip'
reference=repo/'Threadmark-12.0-Update-from-11.9.zip'
assert digest(archive)=='4c008291493bf1ea76d719912526e92d10a380e34df344070e300b66c0c1102a'
assert digest(reference)=='e2f4a15b53ef1929242617d48c4c94e64358ca9e2506dccfe46b4ec693730263'
with ZipFile(reference) as z:
    ref={n:(s,h) for n,s,h,c in json.loads(z.read('manifest.json'))['files']}
with ZipFile(archive) as z:
    rows,_,_=manifest(z,'11.6','12.0')
    assert {n:(s,h) for n,s,h,c in rows}==ref
target=repo/'verified-12.0'
start=time.monotonic()
materialise(app,archive,target,'11.6','12.0',probe)
assert all((target/n).stat().st_size==s and digest(target/n)==h for n,(s,h) in ref.items())
assert 'VERSION = "12.0"' in (target/'release.py').read_text()
print('PASS exact 11.6 -> 12.0 production updater and offline startup, all',len(rows),'target hashes, seconds',round(time.monotonic()-start,2))
