"""Qualify the exact upgrade from the launcher's unmodified 12.0 base.

Fixture uses a disposable signing key solely inside the base supervisor
process. The live phase uses the original command and actual enrolled key.
"""
import hashlib,json,os,queue,re,shutil,subprocess,sys,threading,time,urllib.request,zipfile
from pathlib import Path

assert os.name=="nt" and os.getenv("GITHUB_ACTIONS")=="true"
APP=Path("baseline/App").resolve()
DATA=Path("fresh-delivery-workspace").resolve()
DELTA=Path("tested/Threadmark-12.0.1-Update-from-12.0.zip").resolve()
HASH="ec2527d1c50c96fbcc96306fcdb32c570d25bfc33a11e19892baedd020aac297"
BASE="12.0";TARGET="12.0.1"
ENV=dict(os.environ,THREADMARK_HOME=str(DATA),ODDWORKS_UI="1",HF_HUB_OFFLINE="1")
for name in ("PYTHONPATH","PYTHONHOME","TURNNOTE_HOME","ODDWORKS_ACTION","THREADMARK_MANAGED_ROOT","THREADMARK_MANAGED_DATA","THREADMARK_LAUNCH_ROOT","THREADMARK_MANAGED_OPEN"):
    ENV.pop(name,None)
ENV["FFMPEG"]=str(APP/"runtime/site/imageio_ffmpeg/binaries/ffmpeg-win-x86_64-v9.0.2.exe")
PYTHON=APP/"runtime/python.exe"
PINS={"runtime/python.exe":"4d6f5f81a4bca11191c4c7c6b43632694d0a4ce74e068619d8fdc161d469859a",
      "server.py":"5d3985b5a50b96d2ed9c27b6ac6a38e007728418fd8c57d7f2fbc4e0d5d44c62",
      "gate.py":"93534baeee797b0e9a4758ce4123877fa60122a104f728959d53a8f661b4b6f9",
      "desktop_updates.py":"e93b375f42d825f3cd4010b375af150bd24c97ce3c0980181eb413b47cd9ca52"}
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def pins():
    for k,v in PINS.items():assert sha(APP/k)==v,k

def api(url,endpoint,payload=None):
    req=urllib.request.Request(url+endpoint,data=None if payload is None else json.dumps(payload).encode(),
        headers={"X-Threadmark":"1","Content-Type":"application/json"})
    with urllib.request.urlopen(req,timeout=5) as response:return json.load(response)

def launch(expected,fixture_pub=None,itr=0,previous_pref=False):
    # Fixture overrides only the verifier's in-memory public key; the real
    # product files, exact ZIP, update manager and managed child are unchanged.
    if fixture_pub:
        code=("import gate, desktop_updates, runpy, sys; "
              "gate.KEY=bytes.fromhex(sys.argv[1]); "
              "gate.remote=desktop_updates.remote=lambda *a,**k:None; "
              "sys.argv=['server.py','--no-open'];runpy.run_path('server.py',run_name='__main__')")
        command=[PYTHON,"-B","-X","utf8","-u","-c",code,fixture_pub]
    else:command=[PYTHON,"-B","-X","utf8","-u",APP/"server.py","--no-open"]
    cmd=[str(x) for x in command]
    p=subprocess.Popen(cmd,cwd=APP,env=ENV,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding="utf8",errors="replace")
    lines=queue.Queue()
    def collect():
        for line in p.stdout:
            lines.put(line.rstrip())
    threading.Thread(target=collect,daemon=True).start()
    url=None
    try:
        deadline=time.monotonic()+240
        while time.monotonic()<deadline:
            if p.poll() is not None:raise RuntimeError("Base supervisor exited "+str(p.returncode))
            try:line=lines.get(timeout=.5)
            except queue.Empty:continue
            if re.fullmatch(r"http://127\.0\.0\.1:\d+/[A-Za-z0-9_-]{32}/",line):
                url=line
                break
            print(line,flush=True)
        assert url, "Local service did not announce a URL"
        assert api(url,"api/ping")=={}
        with urllib.request.urlopen(url,timeout=5) as response:
            assert b"<title>Threadmark</title>" in response.read()
        assert api(url,"api/updates")["version"]==expected
        docs=api(url,"api/projects")
        if previous_pref:assert docs["preferences"]["language"]=="it" and docs["preferences"]["processing"]=="quiet"
        assert (DATA/"projects"/"keep.txt").read_bytes()==b"preserved recording fixture"
        if expected==TARGET:
            prefs=api(url,"api/preferences",dict(model="auto",language="en",speakers=1,processing="balanced"))
            assert prefs["model"]=="rapid",prefs
        # The next launch must still see stored preferences, not reset the DB.
        prefs=api(url,"api/preferences",dict(model="turbo",language="it",speakers=2,processing="quiet"))
        assert prefs["language"]=="it"
        api(url,"api/quit",{})
        assert p.wait(timeout=45)==0
        pins()
        print("PASS original 12.0 supervisor launch",itr,"actual running",expected,"and clean exit",flush=True)
    finally:
        if p.poll() is None:
            if url:
                try:api(url,"api/quit",{})
                except Exception:pass
            try:p.wait(timeout=5)
            except subprocess.TimeoutExpired:p.kill();p.wait()
    assert (DATA/"projects"/"keep.txt").read_bytes()==b"preserved recording fixture"

def stage_fixture():
    openssl=shutil.which("openssl") or r"C:\Program Files\Git\usr\bin\openssl.exe"
    temp=Path("fixture-signing").resolve();temp.mkdir()
    key=temp/"test.pem"
    subprocess.run([openssl,"genpkey","-algorithm","ED25519","-out",str(key)],check=True)
    pub=subprocess.check_output([openssl,"pkey","-in",str(key),"-pubout","-outform","DER"])[-32:].hex()
    msg=json.dumps(dict(product="Threadmark/windows-x64/preview-v1",base=BASE,version=TARGET,
        size=DELTA.stat().st_size,sha256=HASH,expires=int(time.time())+3600),separators=(",",":")).encode()
    file=temp/"msg";file.write_bytes(msg)
    sig=subprocess.check_output([openssl,"pkeyutl","-sign","-rawin","-inkey",str(key),"-in",str(file)])
    assert len(sig)==64
    inbox=DATA/"Updates"/"Inbox";inbox.mkdir(parents=True,exist_ok=True)
    dest=inbox/DELTA.name
    shutil.copyfile(DELTA,dest);dest.with_suffix(".receipt").write_bytes(sig+msg)
    shutil.rmtree(temp)
    return pub

def signed_notice():
    code=("from pathlib import Path;import gate,update_feed,threading,tempfile;"
          "t=tempfile.TemporaryDirectory();d=update_feed.remote(gate.FEED,'12.0',Path(t.name),threading.Event(),check_only=True);"
          "assert d and d['version']=='12.0.1' and d['sha256']=='"+HASH+"'")
    for attempt in range(18):
        r=subprocess.run([str(PYTHON),"-B","-X","utf8","-c",code],cwd=APP,env=ENV,capture_output=True,timeout=45)
        if r.returncode==0:
            print("PASS live production-signed 12.0.1 notice and exact digest",flush=True)
            return
        print("Waiting for signed update publication",attempt+1,r.stderr.decode("utf8","replace")[-1000:],flush=True)
        time.sleep(15)
    raise RuntimeError("Production signed notice unavailable")

def main():
    pins()
    assert not DATA.exists()
    (DATA/"projects").mkdir(parents=True)
    (DATA/"projects"/"keep.txt").write_bytes(b"preserved recording fixture")
    live="--live" in sys.argv
    if live:
        signed_notice()
        launch(TARGET,itr=1)
        launch(TARGET,itr=2,previous_pref=True)
    else:
        assert sha(DELTA)==HASH and DELTA.stat().st_size==534955
        with zipfile.ZipFile(DELTA) as z:assert z.testzip() is None
        pub=stage_fixture()
        launch(TARGET,pub,1)
        launch(TARGET,pub,2,True)
    state=json.loads((DATA/"Updates"/"state.json").read_bytes())
    assert (state["current"],state["previous"],state["trial"])==(TARGET,BASE,""),state
    log=(DATA/"Logs"/"desktop.log").read_text("utf8")
    assert log.count("Update verified")==1,log
    assert (DATA/"Updates"/"Versions"/TARGET/"release.py").is_file()
    print("PASS one update, retained 12.0 recovery copy, preferences preserved, two starts and exits",flush=True)
main()
