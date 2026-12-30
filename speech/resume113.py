"""Verify the exact 11.2 to 11.3 Turbo transfer resumes cleanly in a private disposable directory."""
from measure import APP,DIR,run,FF
import tempfile,os,sys,subprocess,hashlib,json,time,shutil
from pathlib import Path
from fixtures import test_set
sys.path.insert(0,str(APP/'engine'))
import model_cache
test_set('it_it',75,skip=16)
model_cache.prepare(APP/'models','turbo',1,lambda *a:None)
with tempfile.TemporaryDirectory() as tmp:
    tmp=Path(tmp)
    cache=tmp/'recovery';output=tmp/'data.json'
    env=dict(os.environ,THREADMARK_HOME=str(tmp),FFMPEG=str(FF),THREADMARK_MODEL_ID='turbo',
             THREADMARK_ACCELERATOR='cpu',THREADMARK_CPU_MODE='balanced',HF_HUB_OFFLINE='1',OPENBLAS_NUM_THREADS='1',
             OMP_NUM_THREADS='2',TOKENIZERS_PARALLELISM='false',THREADMARK_CHECKPOINT_DIR=str(cache))
    cmd=[APP/'runtime/python.exe','-B','-X','utf8','-u',APP/'engine/run.py','--audio',DIR/'it_it.wav',
           '--output',output,'--models',APP/'models','--model','turbo','--speakers','0','--language','it','--detail','efficient']
    with subprocess.Popen(cmd,env=env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL) as p:
        try:
            for i in range(1200):
                windows=list(cache.glob('*.window'))
                if len(windows)>=2:break
                if p.poll()!=None:raise RuntimeError("Worker exited before two full windows")
                time.sleep(.25)
            else:raise RuntimeError('Initial checkpoint timeout')
        finally:
            if p.poll()==None:p.terminate()
            p.wait(timeout=30)
    assert not output.exists()
    print('PASS stop real process after two durable Italian windows')
    one,two=sorted(windows,key=lambda w:w.stat().st_mtime_ns)[:2]
    first=(one.stat().st_mtime_ns,hashlib.sha256(one.read_bytes()).hexdigest())
    two.write_bytes(b'incomplete')
    import zipfile
    archive=APP.parent.parent/'dist'/'Threadmark-11.3-Update-from-11.2.zip'
    assert hashlib.sha256(archive.read_bytes()).hexdigest()=='3abbb7ff50f8a93847b35f859a0b2ef1b620cc081b2223d9228754b21db932d5'
    with zipfile.ZipFile(archive) as z:
        manifest=json.loads(z.read("manifest.json"))
        assert manifest["version"]=="11.3" and manifest["base"]=="11.2"
        for path,size,digest,changed in manifest["files"]:
            if changed:
                data=z.read("changes/"+path)
                assert len(data)==size and hashlib.sha256(data).hexdigest()==digest
                dest=(APP/path).resolve()
                assert dest.is_relative_to(APP) and dest.is_file()
                dest.write_bytes(data)
    print("PASS applied staged delta to interrupted 11.2 worker payload")
    saved,score=run('resume with damaged checkpoint',loc='it_it',lang='it',model='turbo',flags=('--detail','efficient'),cache=str(cache))
    assert first==(one.stat().st_mtime_ns,hashlib.sha256(one.read_bytes()).hexdigest())
    # The damaged 11.2 key must be ignored. 11.3 writes the repaired window
    # under a different key. Count new windows against an independent run.
    assert two.read_bytes()==b'incomplete'
    rebuilt=set(cache.glob('*.window'))-{one,two}
    import checkpoints
    for w in rebuilt:
        checkpoints._read(w,bytes.fromhex(w.stem))
    assert rebuilt
    independent=tmp/'fresh'
    fresh,control=run('fresh independent Italian',loc='it_it',lang='it',model='turbo',flags=('--detail','efficient'),cache=str(independent))
    assert len(rebuilt)+1==len(list(independent.glob('*.window')))
    assert saved['segments']==fresh['segments']
    assert saved['evidence']['language']=='it' and saved['evidence']['backend']=='CPU INT8'
    print('PASS real resume, damaged window restored, fresh segment and timestamp equality')