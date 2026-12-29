"""Integration checks on Windows runner using only synthetic data in a disposable workspace."""
import hashlib,json,os,time,sys,subprocess,urllib.request,contextlib,tempfile,shutil,zipfile,threading,queue
from pathlib import Path
from build import ROOT,APP,OUT,EXE,compile_cs,pack,sha,HERE

def call(*args,**opts):
    return subprocess.run(list(args),check=True,timeout=420,**opts)

def api(url,action,payload=None):
    h={"X-Threadmark":"1","Content-Type":"application/json"}
    body=None if payload is None else json.dumps(payload).encode()
    with urllib.request.urlopen(urllib.request.Request(url+'api/'+action,body,headers=h),timeout=25) as response:
        return json.load(response)
def live(folder,env,expected,outer=False):
    app=folder/'App'
    python=app/'runtime/python.exe'
    if outer:
        proc=subprocess.Popen([folder/'Threadmark.exe'],cwd=folder,env=env)
    else:
        proc=subprocess.Popen([python,'-B','-X','utf8','-u','server.py','--no-open'],cwd=app,env=env,stdout=subprocess.PIPE)
    try:
        session=Path(env['THREADMARK_HOME'])/'session'
        for i in range(600):
            if proc.poll() is not None:raise RuntimeError("Application exited too soon: "+str(proc.returncode))
            if session.exists():
                try:
                    with session.open('rb') as f:
                        f.seek(1)
                        url=f.read(512).decode('ascii').strip()
                    if url.startswith("http://127.0.0.1:") and api(url,'updates')["version"]==expected:break
                except (OSError,ValueError):pass
            time.sleep(.2)
        else:raise RuntimeError("Local API did not start "+expected)
        assert api(url,'updates')["version"]==expected
        with urllib.request.urlopen(url,timeout=12) as resp: assert resp.status==200 and b'Threadmark' in resp.read()
        api(url,'quit',{})
        assert proc.wait(timeout=35)==0
        print("PASS","GUI launcher" if outer else "embedded server",expected,"local page, API, normal exit",flush=True)
    finally:
        if proc.poll() is None:proc.kill();proc.wait()

def main():
    assert os.getenv("RUNNER_ENVIRONMENT")=="github-hosted" or os.environ.get('GITHUB_ACTIONS')=='true'
    table=pack()
    text=(HERE/'Desktop.cs').read_text(encoding='utf8').replace('11.0.1.0','11.0.2.0')
    (ROOT/'Next.cs').write_text(text,encoding='utf8')
    compile_cs(ROOT/"Next.exe","Shell.cs","SetupCore.cs",ROOT/"Next.cs")
    test=ROOT/'Test.exe'
    compile_cs(test,'Shell.cs','SetupCore.cs','Test.cs',console=True)
    with tempfile.TemporaryDirectory(prefix="TM checks ") as tmp:
        folder=Path(tmp).resolve()/'Custom App Folder'
        data=Path(tmp).resolve()/'Workspace'
        data.mkdir()
        (data/'projects').mkdir()
        marker=data/'projects'/'keep.txt'
        marker.write_bytes(b'preserved')
        app=folder/'App'
        env=dict(os.environ,THREADMARK_HOME=str(data),HF_HUB_OFFLINE='1',FFMPEG=str(app/'runtime/site/imageio_ffmpeg/binaries/ffmpeg-win-x86_64-v9.0.2.exe'))
        def op(action):call(test,action,folder,EXE,env=env)
        op("view")
        print('PASS launch and setup forms and control geometry',flush=True)
        op('install')
        print('PASS file verification, Desktop and Start menu shortcuts',flush=True)
        p=app/'runtime/python.exe'
        # Verify signature with the actual bundled OpenSSL implementation.
        call(p,'-B','-X','utf8','-c',"from gate import KEY;from update_feed import checked_index;import pathlib,sys;assert checked_index(pathlib.Path(sys.argv[1]).read_bytes(),KEY,'10.3')['version']=='10.4';print('PASS published 10.4 release notice')",ROOT/'from-10.3.release',cwd=app,env=env)
        live(folder,env,'11.0.1',True)
        live(folder,env,'11.0.1')
        db=data/'threadmark.sqlite3'
        assert db.exists()
        import sqlite3
        with contextlib.closing(sqlite3.connect(db)) as conn:
            conn.execute("CREATE TABLE IF NOT EXISTS test_preservation(k TEXT)")
            conn.execute("INSERT INTO test_preservation VALUES ('retained')")
            conn.commit()
        if (HERE/"cycle.py").exists():
            call(p,'-B','-X','utf8','-u',HERE/"cycle.py",ROOT,cwd=app,env=env)
        assert marker.read_bytes()==b'preserved'
        (app/'web/index.html').write_bytes(b'broken test')
        op('install')
        assert sha(app/'web/index.html')==table['web/index.html'][1]
        print("PASS repair",flush=True)
        (folder/"Keep my file.txt").write_text("keep")
        op("remove")
        assert (folder/"Keep my file.txt").read_text()=="keep"
        (folder/"Keep my file.txt").unlink()
        op('install')
        live(folder,env,'11.0.1')
        op('remove')
        with contextlib.closing(sqlite3.connect(db)) as conn:
            assert conn.execute('select k from test_preservation').fetchone()[0]=='retained'
        assert marker.read_bytes()==b'preserved'
        print('PASS reinstall, removal and preservation',flush=True)
        for log in (data/'Logs').glob('*.log'):
            lines=log.read_text('utf8')
            assert "127.0.0.1" not in lines
            print("Log",log.name,lines[-600:],flush=True)
    from delta import create
    create(table)
if __name__=='__main__':main()
