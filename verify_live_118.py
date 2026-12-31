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
    for previous,following in (("10.2","10.3"),("10.3","10.4"),("10.4","11.0.1"),("11.0.1","11.1"),("11.1","11.2")):
        with tempfile.TemporaryDirectory() as tmp_previous:
            dest=Path(tmp_previous)
            offer=feed.remote(cfg,previous,dest,event,check_only=True)
            assert offer and offer["version"]==following
            item=feed.remote(cfg,previous,dest,event,expected=offer)
            with zipfile.ZipFile(dest/item) as archive:
                assert not archive.testzip()
    doc=feed.remote(cfg,'11.2',folder,event,check_only=True)
    assert doc and doc['version']=='11.3' and doc['sha256']==sys.argv[1]
    next_offer=feed.remote(cfg,'11.3',folder,event,check_only=True)
    assert next_offer and next_offer['version']=='11.4' and next_offer['sha256']==sys.argv[2]
    next_name=feed.remote(cfg,'11.3',folder,event,expected=next_offer)
    with zipfile.ZipFile(folder/next_name) as z:
        rows,_,_=manifest(z,'11.3','11.4')
        assert not z.testzip()
        assert all(not changed for k,n,h,changed in rows if k.startswith(('models/','runtime/','analysis_models/')))
    third_offer=feed.remote(cfg,'11.4',folder,event,check_only=True)
    assert third_offer and third_offer['version']=='11.5' and third_offer['sha256']==sys.argv[3]
    third_name=feed.remote(cfg,'11.4',folder,event,expected=third_offer)
    with zipfile.ZipFile(folder/third_name) as z:
        rows,_,_=manifest(z,'11.4','11.5')
        assert not z.testzip()
        assert all(not changed for k,n,h,changed in rows if k.startswith(('models/','runtime/','analysis_models/')))
    fourth_offer=feed.remote(cfg,'11.5',folder,event,check_only=True)
    assert fourth_offer and fourth_offer['version']=='11.6' and fourth_offer['sha256']==sys.argv[4]
    fourth_name=feed.remote(cfg,'11.5',folder,event,expected=fourth_offer)
    with zipfile.ZipFile(folder/fourth_name) as z:
        rows,_,_=manifest(z,'11.5','11.6')
        assert not z.testzip()
        assert all(not changed for k,n,h,changed in rows if k.startswith(('models/','runtime/','analysis_models/')))
    fifth_offer=feed.remote(cfg,'11.6',folder,event,check_only=True)
    assert fifth_offer and fifth_offer['version']=='11.7' and fifth_offer['sha256']==sys.argv[5]
    fifth_name=feed.remote(cfg,'11.6',folder,event,expected=fifth_offer)
    with zipfile.ZipFile(folder/fifth_name) as z:
        rows,_,_=manifest(z,'11.6','11.7')
        assert not z.testzip()
        assert all(not changed for k,n,h,changed in rows if k.startswith(('models/','runtime/','analysis_models/')))
    sixth_offer=feed.remote(cfg,'11.7',folder,event,check_only=True)
    assert sixth_offer and sixth_offer['version']=='11.8' and sixth_offer['sha256']==sys.argv[6]
    sixth_name=feed.remote(cfg,'11.7',folder,event,expected=sixth_offer)
    with zipfile.ZipFile(folder/sixth_name) as z:
        rows,_,_=manifest(z,'11.7','11.8')
        assert not z.testzip()
        assert all(not changed for k,n,h,changed in rows if k.startswith(('models/','runtime/','analysis_models/')))
    assert feed.remote(cfg,'11.8',folder,event,check_only=True) is None
    name=feed.remote(cfg,'11.2',folder,event,expected=doc)
    with zipfile.ZipFile(folder/name) as z:
        rows,_,_=manifest(z,'11.2','11.3')
        assert not z.testzip()
        assert all(not changed for k,n,h,changed in rows if k.startswith(('models/','runtime/','analysis_models/')))
"""
def run():
    for delay in [0,12,26,42,60,70,80,90]:
        time.sleep(delay)
        res=subprocess.run([app/'runtime/python.exe','-B','-X','utf8','-c',script,os.environ['EXPECTED_DELTA'],os.environ['EXPECTED_NEXT'],os.environ['EXPECTED_THIRD'],os.environ['EXPECTED_FOURTH'],os.environ['EXPECTED_FIFTH'],os.environ['EXPECTED_SIXTH']],cwd=app,env=env,timeout=140,capture_output=True)
        if res.returncode==0:break
        print('Checking signed public update cache',res.returncode,flush=True)
    else:raise RuntimeError('Cannot validate published notices')
    print('PASS signed notices and live downloads from 10.2 through 11.8, ZIP integrity and 11.2 manifest reader',flush=True)
    (data/'projects').mkdir(parents=True,exist_ok=True)
    marker=data/'projects/retain-qa.txt'
    marker.write_text('preserve')
    for attempt,target in enumerate(("11.3","11.4","11.5","11.6","11.7","11.8","11.8")):
        proc=subprocess.Popen([root/'Threadmark.exe'],cwd=root,env=env)
        for n in range(900):
            try:
                with (data/'session').open('rb') as f:f.seek(1);url=f.read(512).decode('ascii').strip()
                if url.startswith('http://127.0.0.1:') and api(url,'updates')['version']==target:break
            except (OSError,ValueError):pass
            time.sleep(.25)
        else:raise RuntimeError('Installed application did not reach '+target)
        docs=api(url,'projects')
        assert 'base.en' in docs['models'] and docs['projects']
        if attempt==0:
            api(url,'preferences',dict(model='turbo',language='it',speakers=2,detail='efficient',processing='quiet'))
        else:
            assert docs['preferences']['language']=='it' and docs['preferences']['processing']=='quiet'
        if target in ('11.5','11.6','11.7','11.8'):
            # New model remains opt-in and absent on an ordinary update.
            assert 'rapid' not in docs['models']
            api(url,'preferences',dict(model='rapid',language='nl',speakers=1))
            api(url,'preferences',dict(model='turbo',language='it',speakers=2,detail='efficient',processing='quiet'))
        if target in ('11.7','11.8'):
            for lang in ('ro','sv'):
                api(url,'preferences',dict(model='turbo',language=lang,speakers=1))
            api(url,'preferences',dict(model='turbo',language='it',speakers=2,detail='efficient',processing='quiet'))
        api(url,'quit',{})
        assert proc.wait(timeout=60)==0
        time.sleep(4)
        assert marker.read_text()=='preserve'
        print('PASS original bootstrap launch',attempt+1,'actual running',target,'project and preferences retained',flush=True)
    log=(data/'Logs/desktop.log').read_text(encoding='utf8')
    assert log.count('Update verified')==6 and 'Up to date 11.8 11.8' in log
    assert '11.8.0 Launcher opened' in (data/'Logs/launcher.log').read_text(encoding='utf8')
    print('PASS no redownload and new launcher active',flush=True)
run()
