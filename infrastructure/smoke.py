import subprocess,os,tempfile,sys,json,zipfile,shutil
from recover import check,ROOT
app=ROOT/'recovered'
py=app/'runtime/python.exe'
ff=app/'runtime/site/imageio_ffmpeg/binaries/ffmpeg-win-x86_64-v9.0.2.exe'
with zipfile.ZipFile(ROOT/'Threadmark-10.4-Update-from-10.3.zip') as z:
    for name,size,sha,_ in json.loads(z.read("manifest.json"))["files"]:
        if name.startswith(("models/","analysis_models/","engine/assets/")) and not check(app/name,size,sha):
            raise ValueError("Incorrect weights "+name)
with tempfile.TemporaryDirectory() as t:
    env=dict(os.environ,THREADMARK_HOME=t,FFMPEG=str(ff),HF_HUB_OFFLINE="1",HF_HUB_DISABLE_TELEMETRY="1",TOKENIZERS_PARALLELISM="false",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="2")
    for args in (["server.py","--update-probe","10.4"],["desktop_check.py"]):
        p=subprocess.run([py,"-B","-X","utf8","-u",*args],cwd=app,env=env,timeout=480)
        if p.returncode:
            subprocess.run([py,"-B","-X","utf8","-u","-c","import desktop_check as d; list(d.check())"],cwd=app,env=env,timeout=480)
            p.check_returncode()
