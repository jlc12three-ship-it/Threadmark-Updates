import json,os,shutil,sys,hashlib,subprocess,time,urllib.request
from pathlib import Path
from gui import install,controls,user
from verify import api,live

def main():
    assert os.getenv("GITHUB_ACTIONS")=="true" and os.getenv("RUNNER_OS")=="Windows"
    base=Path(os.environ["LOCALAPPDATA"])
    exe=Path('dist/Threadmark-11.0.1-Setup.exe').resolve()
    root=base/'Programs/Oddworks/Threadmark'
    data=base/'Threadmark-7.3-Preview'
    assert not root.exists() and not data.exists()
    env=dict(os.environ)
    for n in ("THREADMARK_HOME","TURNNOTE_HOME","PYTHONPATH","PYTHONHOME","FFMPEG","VIRTUAL_ENV"):
        env.pop(n,None)
    env["PATH"]=os.environ["WINDIR"]+"\\System32;"+os.environ["WINDIR"]
    install(exe,env,"Install")
    assert (root/'Threadmark.exe').exists()
    cached=base/'Oddworks/Threadmark/Repair/Setup.exe'
    with cached.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==os.environ["EXPECTED_SETUP"]
    p=subprocess.Popen([root/'Threadmark.exe'],cwd=root,env=env)
    try:
        for _ in range(350):
            if p.poll()!=None:raise RuntimeError('Unexpected exit')
            try:
                with (data/'session').open('rb') as f:f.seek(1); url=f.read(512).decode('ascii').strip()
                if url.startswith('http://127.0.0.1:') and api(url,'updates')['version']=='11.0.1':break
            except (ValueError,OSError):pass
            time.sleep(.2)
        else:raise RuntimeError("No server session")
        project=api(url,"projects")
        assert "base.en" in project["models"] and project['projects']
        api(url,'preferences',dict(model="base.en",speakers=2,processing="quiet",voiceMode="standard",noiseMode="original",reviewMode="manual"))
        api(url,'quit',{})
        assert p.wait(timeout=30)==0
        print("PASS clean default setup, launch with Windows-only PATH, project API, preferences and exit")
    finally:
        if p.poll()==None:p.kill()
    corrupted=root/'App/web/index.html'
    corrupted.write_bytes(b'damaged web file')
    install(cached,env,"Repair installation")
    assert b'Threadmark' in corrupted.read_bytes()
    with (data/'threadmark.sqlite3').open('rb') as f:
        before=hashlib.file_digest(f,'sha256').hexdigest()
    print('PASS repair from local installer cache')
    with subprocess.Popen([root/'Threadmark.exe','--uninstall'],cwd=base,env=env) as p:
        for _ in range(100):
            choices=controls(p.pid)
            affirmative=next((name for name in choices if name.replace('&','')=='Yes'),None)
            if affirmative:
                user.PostMessageW(choices[affirmative][0],0xF5,0,0)
                break
            time.sleep(.1)
        else:
            p.kill()
            raise RuntimeError("Windows uninstall prompt not found")
        assert p.wait(timeout=22)==0
    for _ in range(700):
        if not (root/'Threadmark.exe').exists() and not cached.exists():break
        time.sleep(.2)
    else:raise RuntimeError("Uninstaller did not finish")
    with (data/'threadmark.sqlite3').open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==before
    print("PASS real uninstall, preferences and workspace unchanged")
if __name__=='__main__': main()
