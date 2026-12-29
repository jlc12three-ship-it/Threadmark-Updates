"""Run on Windows CI after the staged installer and notices have been published."""
import json,sys,os,hashlib,threading,tempfile,time,urllib.request,zipfile,shutil
from pathlib import Path
from recover import ROOT
from gui import install
from verify import live
app=ROOT/'recovered'
sys.path.insert(0,str(app))
import update_feed
from update_package import manifest
lib=app/'runtime/libcrypto-3.dll'
lib.parent.mkdir(exist_ok=True)
shutil.copyfile(next(Path(sys.base_prefix).rglob('libcrypto-3.dll')),lib)
assert os.getenv('RUNNER_OS')=='Windows' and os.getenv("GITHUB_ACTIONS")=="true"
with tempfile.TemporaryDirectory() as tmp:
    inbox=Path(tmp)
    config=json.loads((ROOT/'publisher.json').read_text())
    event=threading.Event()
    for delay in [0,10,15,30,45,60,80,90]:
        time.sleep(delay)
        try:
            notice=update_feed.remote(config,"10.4",inbox,event,check_only=True)
            if not notice or notice["version"]!="11.0.1":continue
            assert update_feed.remote(config,"11.0.1",inbox,event,check_only=True) is None
            break
        except Exception as error:
            print("Waiting for raw feed",type(error).__name__,str(error)[:120],flush=True)
    else:raise ValueError("Notice did not propagate")
    name=update_feed.remote(config,"10.4",inbox,event,expected=notice)
    assert notice['sha256']=='cefd5c6c482fe64625aa6cbc9be10e7f27df8e612251e8c77f66632b4c96990d'
    with zipfile.ZipFile(inbox/name) as z:
        rows,_,_=manifest(z,"10.4","11.0.1")
        assert not z.testzip()
        assert all(not changed for path,_,_,changed in rows if path.startswith(("models/","analysis_models/")))
    print("PASS signed notice, 10.4 discovery and download, complete manifest, no repeated update",name,notice["size"])
    url="https://github.com/jlc12three-ship-it/Threadmark-Updates/releases/download/v11.0.1/Threadmark-11.0.1-Setup.exe"
    exe=inbox/"Threadmark-11.0.1-Setup.exe"
    with urllib.request.urlopen(url,timeout=90) as resp, exe.open("wb") as out:
        h=hashlib.sha256()
        while chunk:=resp.read(1048576):
            h.update(chunk)
            out.write(chunk)
    assert h.hexdigest()=="bb8586c52c25c2760293628976f016def34c6cbeed07fc352d7d7d3e527bd8b2"
    print("PASS anonymous download and SHA-256",h.hexdigest())
    local=Path(os.environ["LOCALAPPDATA"])
    home=local/"Threadmark-7.3-Preview"
    folder=local/"Programs/Oddworks/Threadmark"
    assert not folder.exists() and not home.exists()
    env=dict(os.environ,THREADMARK_HOME=str(home))
    env['PATH']=env["WINDIR"]+"\\System32;"+env["WINDIR"]
    install(exe,env,"Install")
    for _ in range(2):live(folder,env,"11.0.1",True)
    log=(home/"Logs/desktop.log").read_text(encoding="utf8")
    assert log.count("Up to date 11.0.1 11.0.1")>=2 and "Continuing offline" not in log
    assert not list((home/"Updates/Inbox").glob("*.zip"))
    print("PASS installed public setup, two automatic live checks, no package re-download",flush=True)
