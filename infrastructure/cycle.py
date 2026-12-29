"""Run on the packaged Windows interpreter. Nothing here ships to a desktop."""
from pathlib import Path
import json,os,sys,hashlib,zipfile,subprocess,shutil,tempfile,time,urllib.request,io,threading
from unittest.mock import patch
from contextlib import suppress
import gate,desktop_updates as du,update_feed as feed
from update_package import PRODUCT,Invalid,digest
from release import VERSION
root=Path.cwd()
ci=Path(sys.argv[1])
data=Path(os.environ["THREADMARK_HOME"]).resolve()
nxt="11.0.2"
openssl=shutil.which("openssl") or r"C:\Program Files\Git\usr\bin\openssl.exe"
def exercise(t):
    key=t/"test.pem"
    subprocess.run([openssl,"genpkey","-algorithm","ED25519","-out",key],check=True)
    pub=subprocess.check_output([openssl,"pkey","-in",key,"-pubout","-outform","DER"])[-32:]
    gate.FEED=dict(url="https://unit.invalid/channel",publicKey=pub.hex())
    gate.KEY=pub
    # Disposable copy on a hosted runner only. The test key is never published.
    assert os.getenv("GITHUB_ACTIONS")=="true" and os.getenv("RUNNER_ENVIRONMENT")=="github-hosted"
    (root/"publisher.json").write_text(json.dumps(gate.FEED),encoding="utf8")
    pkg=t/"change.zip"
    files=[]
    changed={"release.py":(root/"release.py").read_bytes().replace(b'11.0.1',b'11.0.2'),
             "Threadmark.exe":(ci/"Next.exe").read_bytes()}
    with zipfile.ZipFile(pkg,"w",zipfile.ZIP_DEFLATED) as z:
        for path in sorted(root.rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts:continue
            name=path.relative_to(root).as_posix()
            if name in changed:
                b=changed[name]
                z.writestr("changes/"+name,b)
                files.append([name,len(b),hashlib.sha256(b).hexdigest(),True])
            else:files.append([name,path.stat().st_size,digest(path),False])
        z.writestr("manifest.json",json.dumps(dict(product=PRODUCT,base=VERSION,version=nxt,files=files)))
    assert len(files)>7000 and pkg.stat().st_size<2*1024*1024
    print("PASS delta, only two changed files",pkg.stat().st_size,flush=True)
    payload=pkg.read_bytes()
    def sign(base,target,expires=1800):
        msg=json.dumps(dict(product=PRODUCT,base=base,version=target,sha256=digest(pkg),size=len(payload),expires=int(time.time())+expires)).encode()
        p=t/'message';p.write_bytes(msg)
        return subprocess.check_output([openssl,'pkeyutl','-sign','-rawin','-inkey',key,'-in',p])+msg
    notice=sign(VERSION,nxt)
    for bad in (notice[:-1]+b'!',sign(VERSION,nxt,-1),sign("10.4",nxt)):
        try:feed.checked_index(bad,pub,VERSION)
        except Invalid:pass
        else:raise AssertionError("Rejected notice was accepted")
    assert feed.checked_index(sign(VERSION,VERSION),pub,VERSION) is None
    print("PASS bad signature, expiry, wrong base and no update",flush=True)
    class Response(io.BytesIO):
        status=200
        def getheader(self,k,v):return str(len(self.getvalue()))
    class Connection:
        def __init__(self,host,*args,**kwargs):assert host=="unit.invalid"
        def request(self,method,path,**kwargs):self.path=path
        def close(self):pass
        def getresponse(self):
            if outcome=="offline":raise OSError("synthetic offline")
            if self.path.endswith('.release'):return Response(notice)
            downloads.append(self.path)
            if outcome=="interrupted":return Response(payload[:4096])
            if outcome=="corrupt":return Response(bytes([payload[0]^1])+payload[1:])
            return Response(payload)
    u=du.Updates(data,root)
    assert u.usable, u.error
    downloads=[]
    with patch.object(feed.http.client,"HTTPSConnection",Connection):
        for outcome in ("interrupted","corrupt","offline"):
            assert gate.before(u)==VERSION and not list(u.inbox.glob("*.part")) and not u.local(VERSION)
            print("PASS",outcome,flush=True)
        outcome="ok"
        name=f"Threadmark-{nxt}-Update-from-{VERSION}.zip"
        (u.inbox/name).write_bytes(payload)
        assert not u.local(VERSION)
        checked=gate.before(u)
        if checked!=nxt:
            print((data/'Logs/desktop.log').read_text(encoding='utf8')[-900:])
        assert checked==nxt, u.error
        assert u.state["trial"]==nxt
        print("PASS staged signed update and startup probe",flush=True)
        with patch.dict(os.environ,{"ODDWORKS_ACTION":"auto"}):
            def open_and_close(url):
                with urllib.request.urlopen(url+'api/updates',timeout=15) as response:
                    assert json.load(response)['version']==nxt
                req=urllib.request.Request(url+"api/quit",data=b"{}",headers={"X-Threadmark":"1","Content-Type":"application/json"})
                with urllib.request.urlopen(req,timeout=15):pass
            # Run the real child outside simulated transport.
            with patch.object(feed.http.client,'HTTPSConnection',original):
                du.run_child(u,nxt,0,open_and_close,False)
            assert u.state['trial']==""
            assert gate.matches(u,nxt,True)
            assert digest(u.folder(nxt)/'Threadmark.exe')==hashlib.sha256(changed['Threadmark.exe']).hexdigest()
            print("PASS child process launch, updated launcher, normal quit",flush=True)
            # Start the original desktop shortcut target and wait for the new
            # executable to record its own version and serve the updated child.
            log=data/"Logs/launcher.log"
            env=dict(os.environ)
            env['PATH']=env['WINDIR']+"\\System32;"+env['WINDIR']
            with patch.object(feed.http.client,'HTTPSConnection',original):
                proc=subprocess.Popen([root.parent/'Threadmark.exe'],cwd=root.parent,env=env)
                assert proc.wait(timeout=35)==0
                for _ in range(300):
                    try:
                        with (data/'session').open('rb') as f:f.seek(1);url=f.read(512).decode('ascii').strip()
                        if url.startswith("http://127.0.0.1:"):
                            open_and_close(url)
                            break
                    except (OSError,ValueError):pass
                    time.sleep(.2)
                else:raise RuntimeError("The updated launcher did not open the child")
                for _ in range(130):
                    lines=log.read_text(encoding="utf-8")
                    if nxt+" Process exit 0" in lines:break
                    time.sleep(.2)
                assert nxt+" Launcher opened" in lines and nxt+" Process exit 0" in lines
                print("PASS original launcher invoked updated executable, server and normal exit")
                time.sleep(.65)
            before=len(downloads)
            notice=sign(nxt,nxt)
            for _ in range(2):
                assert gate.before(du.Updates(data,root))==nxt
            assert len(downloads)==before
            print("PASS two relaunches, no repeated downloads",flush=True)
            u=du.Updates(data,root)
            with patch.dict(os.environ,{"ODDWORKS_ACTION":"restore"}):
                assert gate.before(u)==VERSION
            notice=sign(VERSION,nxt)
            assert gate.before(u)==VERSION and u.state["blocked"]==nxt
            print("PASS rollback and blocked release",flush=True)
            u.write(current=nxt,previous=VERSION,trial=nxt,blocked="")
            assert gate.before(u)==VERSION and u.state["blocked"]==nxt
            print("PASS failed first boot recovery",flush=True)
            u.write(current=nxt,previous=VERSION,trial="",blocked="")
            (u.folder(nxt)/"server.py").write_bytes(b"damaged")
            assert gate.before(u)==VERSION
            assert (data/"projects"/"keep.txt").read_bytes()==b'preserved'
            print("PASS damaged release recovery and data preservation",flush=True)
original=feed.http.client.HTTPSConnection
with tempfile.TemporaryDirectory() as tmp:exercise(Path(tmp))
