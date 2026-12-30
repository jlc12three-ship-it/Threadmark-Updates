"""Check the actual app in Edge. No project data or transcript text goes to logs."""
import contextlib, os, subprocess, tempfile, time, urllib.request, json, wave
from pathlib import Path
from playwright.sync_api import sync_playwright
APP=Path.cwd()
samples=APP.parent.parent/'samples'
def api(url,action,payload=None):
    data=None if payload is None else json.dumps(payload).encode()
    req=urllib.request.Request(url+'api/'+action,data,headers={'X-Threadmark':'1','Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=180) as response:
        return json.load(response)
@contextlib.contextmanager
def session(home):
    env=dict(os.environ,THREADMARK_HOME=str(home),HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',
        FFMPEG=str(next((APP/'runtime/site/imageio_ffmpeg/binaries').glob('ffmpeg*.exe'))),
        OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',TOKENIZERS_PARALLELISM='false')
    with subprocess.Popen([APP/'runtime/python.exe','-B','-X','utf8','-u','server.py','--no-open'],cwd=APP,env=env,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL) as proc:
        try:
            for i in range(360):
                if proc.poll()!=None: raise RuntimeError("App failed at startup")
                try:
                    with (home/'session').open('rb') as f:
                        f.seek(1)
                        url=f.read(512).decode('ascii').strip()
                    if url.startswith('http://127.0.0.1:') and api(url,'updates')['version']=='11.5':break
                except (OSError,ValueError):pass
                time.sleep(.25)
            else: raise RuntimeError('No session')
            yield url
            api(url,'quit',{})
            assert proc.wait(timeout=40)==0
        finally:
            if proc.poll()==None:proc.kill()
def sample(loc):
    with wave.open(str(samples/(loc+'_'+loc+'.wav')),'rb') as f:
        pcm=f.readframes(16000*17)
    out=samples/(loc+'.wav')
    with wave.open(str(out),'wb') as d:
        d.setparams((1,2,16000,0,'NONE','not compressed'))
        d.writeframes(pcm)
    return str(out)
def test(home):
    with session(home) as url, sync_playwright() as play:
        api(url,'queue',{'paused':True})
        browser=play.chromium.launch(channel='msedge',headless=True)
        p=browser.new_page(viewport={'width':1240,'height':800})
        errors=[]
        p.on("pageerror",lambda e:errors.append(str(e)))
        p.goto(url)
        p.wait_for_load_state("networkidle")
        p.locator('button[data-action="settings"]').click()
        def pick(files):
            p.locator('#sidebar button[data-action="new"]').click()
            with p.expect_file_chooser() as chooser:
                p.locator('#form [data-action=pick]').click()
            chooser.value.set_files(files)
        form=p.locator("#form")
        lang=form.locator("select[name=language]")
        reader=form.locator("select[name=model]")
        assert lang.input_value()=='en'
        assert lang.locator("option").all_text_contents()==['English','Italian · Italiano','Slovak · Slovenčina','Spanish · Español','French · Français','German · Deutsch','Portuguese · Português','Polish · Polski','Czech · Čeština','Dutch · Nederlands']
        lang.select_option('it')
        assert reader.input_value()=='turbo'
        assert reader.locator('option:disabled').count()==2
        assert form.locator("#turbo-detail").is_visible()
        lang.select_option('en')
        assert reader.input_value()=='base.en' and not form.locator("#turbo-detail").is_visible()
        lang.select_option('it')
        reader.select_option('small')
        lang.select_option('sk')
        assert reader.input_value()=='turbo' and reader.locator('option:disabled').count()==3
        for code in ('es','fr','de','pt','pl','cs','nl'):
            lang.select_option(code)
            assert reader.input_value()=='turbo' and reader.locator('option:disabled').count()==3
        reader.select_option('rapid')
        assert not form.locator('#turbo-detail').is_visible()
        lang.select_option('sk')
        assert reader.input_value()=='rapid'
        reader.select_option('turbo')
        form.locator("select[name=detail]").select_option('thorough')
        form.locator("button[type=submit]").click()
        p.locator("#dialog").wait_for(state="hidden")
        prefs=api(url,'projects')['preferences']
        assert prefs['language']=='sk' and prefs['detail']=='thorough'
        print('PASS Edge settings, model filtering, keyboard selection, language preferences')
        pick([sample('it')])
        assert lang.input_value()=='sk'
        lang.select_option('it')
        form.locator("select[name=speakers]").select_option("1")
        form.locator("select[name=detail]").select_option("efficient")
        form.locator("button[type=submit]").click()
        p.locator("#dialog").wait_for(state="hidden")
        pick([sample('sk'),sample('sk')])
        assert lang.input_value()=='sk'
        form.locator("select[name=speakers]").select_option("1")
        form.locator("select[name=detail]").select_option("efficient")
        form.locator("button[type=submit]").click()
        p.locator("#form h2",has_text="Processing queue").wait_for()
        p.keyboard.press("Escape")
        p.locator("#dialog").wait_for(state="hidden")
        pick([sample('de')])
        lang.select_option('de')
        reader.select_option('rapid')
        form.locator("select[name=speakers]").select_option("1")
        assert not form.locator('#turbo-detail').is_visible()
        form.locator("button[type=submit]").click()
        p.locator("#dialog").wait_for(state="hidden")
        ids=api(url,'queue')['pending']
        assert len(ids)==4
        assert [api(url,'project/'+key)['language'] for key in ids]==['it','sk','sk','de']
        api(url,'cancel/'+ids.pop(2),{})
        api(url,'preferences',dict(model='base.en',language='en',speakers=1))
        assert not errors, 'Unexpected browser error'
        browser.close()
        print('PASS single recording and batch queue persisted distinct languages')
    with session(home) as url:
        assert api(url,'queue')['pending']==ids
        api(url,'queue',dict(paused=False))
        for i in range(720):
            state=api(url,'queue')
            if not state['pending'] and not state['working']:break
            time.sleep(1)
        for key,language in zip(ids,['it','sk','de']):
            data=api(url,'project/'+key)
            assert data['status']=='ready',data.get('stage')
            assert data['language']==language and data['evidence']['language']==language
            if language=='de':assert data['model']=='rapid' and data['evidence']['backend']=='CPU Rapid TDT'
            assert data['segments'] and len(' '.join(s['text'] for s in data['segments']))>30
            req=dict(start=0,end=12,model="base.en",rev=data['rev'])
            try:api(url,'recheck/'+key,req)
            except urllib.error.HTTPError as e:assert e.code in (400,422)
            else:raise AssertionError("English-only selection should fail")
            req['model']='turbo'
            ret=api(url,'recheck/'+key,req)
            assert ret['segments'] and ret['text'] and ret['model']=='turbo'
            assert api(url,'project/'+key)['rev']==data['rev']
            assert set(ret['text'].casefold().split()) & set((samples/(language+'_'+language+'.txt')).read_text(encoding='utf8').casefold().split())
            print('PASS', language, 'full import, ASR, playback generation, review and no-overwrite')
with tempfile.TemporaryDirectory() as tmp:test(Path(tmp))