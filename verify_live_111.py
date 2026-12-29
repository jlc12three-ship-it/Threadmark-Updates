"""Use the previous public installer to verify discovery, download, update and relaunch."""
import urllib.request,os,time,sys,subprocess,hashlib,shutil,json
from pathlib import Path
from gui import install
from verify import api
assert os.getenv("GITHUB_ACTIONS")=="true" and os.name=="nt"
old=Path("tm.exe").resolve()
local=Path(os.environ['LOCALAPPDATA'])
root=local/'Programs/Oddworks/Threadmark'
data=local/'Threadmark-7.3-Preview'
assert not root.exists() and not data.exists()
env=dict(os.environ,THREADMARK_HOME=str(data))
for x in ('PYTHONPATH','FFMPEG','PYTHONHOME','TURNNOTE_HOME'):
    env.pop(x,None)
env['PATH']=env['WINDIR']+"\\System32;"+env['WINDIR']
install(old,env,'Install')
app=root/'App'
script="""
from pathlib import Path
import json,sys,threading,tempfile,zipfile
import update_feed as feed
from update_package import manifest
cfg=json.loads(Path('publisher.json').read_bytes())
event=threading.Event()
with tempfile.TemporaryDirectory() as tmp:
    folder=Path(tmp)
    for previous,following in (("10.2","10.3"),("10.3","10.4"),("10.4","11.0.1")):
        with tempfile.TemporaryDirectory() as tmp_previous:
            dest=Path(tmp_previous)
            offer=feed.remote(cfg,previous,dest,event,check_only=True)
            assert offer and offer["version"]==following
            item=feed.remote(cfg,previous,dest,event,expected=offer)
            with zipfile.ZipFile(dest/item) as archive:
                assert not archive.testzip()
    doc=feed.remote(cfg,'11.0.1',folder,event,check_only=True)
    assert doc and doc['version']=='11.1' and doc['sha256']==sys.argv[1]
    assert feed.remote(cfg,'11.1',folder,event,check_only=True) is None
    name=feed.remote(cfg,'11.0.1',folder,event,expected=doc)
    with zipfile.ZipFile(folder/name) as z:
        rows,_,_=manifest(z,'11.0.1','11.1')
        assert not z.testzip()
        assert all(not changed for k,n,h,changed in rows if k.startswith(('models/','runtime/','analysis_models/')))
"""
def run():
    for delay in [0,10,20]:
        time.sleep(delay)
        res=subprocess.run([app/'runtime/python.exe','-B','-X','utf8','-c',script,os.environ['EXPECTED_DELTA']],cwd=app,env=env,timeout=140,capture_output=True)
        if res.returncode==0:break
        print('Checking signed public update cache',res.stderr.decode('utf8','replace').splitlines()[-1][:170],flush=True)
    else:raise RuntimeError('Cannot validate published notices')
    print('PASS signed notices and live downloads from 10.2 through 11.1, ZIP integrity and 11.0.1 manifest reader',flush=True)
    (data/'projects').mkdir(parents=True,exist_ok=True)
    marker=data/'projects/retain-qa.txt'
    marker.write_text('preserve')
    for attempt in range(2):
        proc=subprocess.Popen([root/'Threadmark.exe'],cwd=root,env=env)
        for n in range(900):
            try:
                with (data/'session').open('rb') as f:f.seek(1);url=f.read(512).decode('ascii').strip()
                if url.startswith('http://127.0.0.1:') and api(url,'updates')['version']=='11.1':break
            except (OSError,ValueError):pass
            time.sleep(.25)
        else:raise RuntimeError('Installed application did not reach 11.1')
        docs=api(url,'projects')
        assert 'base.en' in docs['models'] and docs['projects']
        if attempt==0:
            api(url,'preferences',dict(model='turbo',language='it',speakers=2,detail='efficient',processing='quiet'))
        else:
            assert docs['preferences']['language']=='it' and docs['preferences']['processing']=='quiet'
        api(url,'quit',{})
        assert proc.wait(timeout=60)==0
        time.sleep(4)
        assert marker.read_text()=='preserve'
        print('PASS', 'existing installation updated' if attempt==0 else 'second shortcut launch and language preference retained',flush=True)
    log=(data/'Logs/desktop.log').read_text(encoding='utf8')
    assert log.count('Update verified')==1 and 'Up to date 11.1 11.1' in log
    assert '11.1.0 Launcher opened' in (data/'Logs/launcher.log').read_text(encoding='utf8')
    print('PASS no redownload and new launcher active',flush=True)
run()