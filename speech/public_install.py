"""Check a public 11.1 Setup.exe with no existing user model cache."""
from pathlib import Path
import os,sys,subprocess,time,hashlib,json,urllib.request
root=Path.cwd()
assert os.name=='nt' and os.getenv('GITHUB_ACTIONS')=='true'
sys.path.insert(0,str(root/'toolbox/infrastructure'))
from gui import install
from verify import api
local=Path(os.environ['LOCALAPPDATA'])
home=local/'Threadmark-7.3-Preview'
folder=local/'Programs/Oddworks/Threadmark'
assert not home.exists() and not folder.exists()
exe=root/'Setup.exe'
with urllib.request.urlopen(os.environ['SETUP_URL'],timeout=90) as r, exe.open('wb') as dest:
    import shutil
    shutil.copyfileobj(r,dest)
with exe.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==os.environ['EXPECTED_SETUP']
env=dict(os.environ)
for key in ('THREADMARK_HOME','TURNNOTE_HOME','FFMPEG','THREADMARK_ACCELERATOR','PYTHONHOME','PYTHONPATH'):env.pop(key,None)
env['PATH']=env['WINDIR']+'\\System32;'+env['WINDIR']
install(exe,env,'Install')
app=folder/'App'
os.chdir(app)
sys.path.insert(0,str(root/'speech'))
import fixtures
checking_sk = os.environ.get("SPEECH_TRIAL", "sk") == "sk"
language,model,unused = ("sk","turbo","small") if checking_sk else ("it","small","turbo")
corpus = language+"_"+language
fixtures.DIR=root/'qa-samples'; fixtures.DIR.mkdir()
fixtures.test_set(corpus,16)
wav=fixtures.DIR/(corpus+'.wav')
with subprocess.Popen([folder/'Threadmark.exe'],env=env,cwd=folder) as proc:
    try:
        for _ in range(400):
            if proc.poll()!=None:raise RuntimeError('Unexpected exit')
            try:
                with (home/'session').open('rb') as f:f.seek(1); url=f.read(512).decode('ascii').strip()
                if url.startswith('http://127.0.0.1:') and api(url,'updates')['version']=='11.1':break
            except (OSError,ValueError):pass
            time.sleep(.2)
        else:raise RuntimeError("No server session")
        docs=api(url,'projects')
        assert model not in docs['models'] and docs['preferences']['processing']=='cuda'
        req=urllib.request.Request(url+f'api/recording?name=example.wav&model={model}&language={language}&speakers=1&detail=efficient',wav.read_bytes(),headers={'Content-Type':'audio/wav','X-Threadmark':'1'})
        with urllib.request.urlopen(req,timeout=60) as resp:key=json.load(resp)['id']
        for i in range(400):
            doc=api(url,'project/'+key)
            if doc['status'] not in ('working','queued'):break
            time.sleep(1)
        assert doc['status']=='ready',doc['stage']
        assert doc['segments'] and doc['language']==doc['evidence']['language']==language
        assert model in api(url,'projects')['models']
        assert not (home/'models'/unused/'model.bin').exists()
        print('PASS in-app first download of only the selected model, automatic hardware selection',language,model,doc['evidence']['backend'],flush=True)
        api(url,'quit',{})
        assert proc.wait(timeout=40)==0
    finally:
        if proc.poll() is None:proc.kill()
# In a separate speech process refuse every new network connection.
script="""import sys,socket,runpy
def offline(*a,**kw):
    raise RuntimeError('No network for replay')
socket.socket.connect=offline
socket.create_connection=offline
sys.path.insert(0,'engine')
runpy.run_module('run',run_name='__main__')
"""
out=root/'second.json'
env['FFMPEG']=str(next((app/'runtime/site/imageio_ffmpeg/binaries').glob('ffmpeg*.exe')))
env['THREADMARK_HOME']=str(home)
env['THREADMARK_MODEL_ID']=model
env['THREADMARK_ACCELERATOR']='cpu'
subprocess.run([app/'runtime/python.exe','-X','utf8','-B','-c',script,'--audio',wav,'--output',out,'--models',home/'models','--model',model,'--speakers','1','--detail','efficient','--language',language],cwd=app,env=env,stdout=subprocess.DEVNULL,timeout=120,check=True)
again=json.loads(out.read_bytes())
assert again['segments'] and again['evidence']['language']==language
assert [s['text'] for s in again['segments']]==[s['text'] for s in doc['segments']]
print('PASS offline model reuse in a new interpreter with network disabled and identical text',language,model)