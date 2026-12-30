"""Isolated language, recovery and option checks in the shipped interpreter."""
import json, os, sys, time, tempfile, subprocess, wave, shutil, threading
from pathlib import Path
from contextlib import closing
from unittest.mock import patch
APP=Path.cwd()
sys.path[:0]=[str(APP),str(APP/'engine')]
os.environ.update(HF_HUB_OFFLINE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',TOKENIZERS_PARALLELISM='false',
                  FFMPEG=str(next((APP/'runtime/site/imageio_ffmpeg/binaries').glob('ffmpeg*.exe'))))
def checks(home):
    os.environ.update(THREADMARK_HOME=str(home))
    import workspace as w,formats
    from engine import speech_language as sl
    import numpy as np,checkpoints,inference,transcription_overlap as trans
    def reject(fn):
        try:fn()
        except ValueError:return
        raise AssertionError("invalid request accepted")
    for lang in ['it','sk','es','fr','de','pt','pl','cs','nl']:
        for model in ['base.en','small.en']:
            reject(lambda:w.settings(model,1,lang))
        for model in sl.MULTILINGUAL:
            if model=='small' and lang not in sl.SMALL_LANGUAGES:
                reject(lambda:w.settings(model,0,lang))
            else:
                assert w.settings(model,0,lang)['language']==lang
    for bad in ['xx','sl','it-IT','en ','',None,[]]:
        reject(lambda:w.settings("turbo",1,bad))
    reject(lambda:w.settings('turbo',1,'it','other'))
    print("PASS explicit language and model validation")
    import recording
    from unittest.mock import Mock
    with patch.dict(os.environ, THREADMARK_ACCELERATOR="cuda"):
        for failure in (False,True):
            m=Mock()
            if failure:m.side_effect=[RuntimeError("unavailable"),object()]
            with patch('ctranslate2.get_cuda_device_count',return_value=1),patch('ctranslate2.get_supported_compute_types',return_value={'float16'}):
                obj,backend=recording.whisper(m,APP/'models/turbo',4)
            assert backend==("CPU INT8" if failure else "CUDA FP16")
    with patch.object(inference,"_logical_cpus",return_value=24):
        for mode,target in [('quiet',1),('balanced',8),('wide',10)]:
            with patch.dict(os.environ, THREADMARK_CPU_MODE=mode):
                assert inference.thread_budget("turbo")==target
    print("PASS simulated GPU routing, CPU fallback, CPU thread limits")
    temp=home/'memo'
    calls=[]
    @checkpoints.cached_read
    def fake(audio,model,start,stop,inside,hotwords,side):
        calls.append(1)
        return [],[]
    data=np.zeros(16000,dtype=np.float32)
    with patch.dict(os.environ,THREADMARK_CHECKPOINT_DIR=str(temp)):
        for lang,detail in [('it','efficient'),('sk','efficient'),('sk','thorough'),('it','efficient')]:
            os.environ.update(THREADMARK_LANGUAGE=lang,THREADMARK_DETAIL=detail)
            fake(data,None,0,1,[],None)
    assert len(calls)==3
    print("PASS no cross-language or cross-mode checkpoint reuse")
    def check_mapping():
        # A concurrent read must never move the ASR seek pointer.
        with tempfile.TemporaryFile() as f:
            length=201*16000
            signal=np.arange(length,dtype=np.float32)
            f.write(signal.tobytes())
            audio=trans.track_audio(f)
            def locate(view,folder,cb):
                assert isinstance(view,np.ndarray) and not view.flags.writeable
                for i in range(21):
                    j=(i*91357)%length
                    assert np.array_equal(signal[j:j+150000],view[j:j+150000])
                return [123]
            with patch.object(inference,'_logical_cpus',return_value=8),patch.object(inference,'_available_bytes',return_value=4*1024**3):
                with inference.early_turns(audio,APP,'turbo','CPU INT8',lambda a,b:0,locate=locate) as finish:
                    assert finish
                    for i in range(21):
                        j=(length-1-i*130003)%length
                        assert np.array_equal(signal[j:j+150000],audio[j:j+150000])
                    assert finish()==[123]
                with patch.dict(os.environ,THREADMARK_CPU_MODE='quiet'):
                    assert not inference.can_overlap(audio,'turbo','CPU INT8')
                with patch.object(inference,'_available_bytes',return_value=1):
                    assert not inference.can_overlap(audio,'turbo','CPU INT8')
                failures=[]
                def transient(view,folder,cb):
                    failures.append(1)
                    if len(failures)==1:raise MemoryError
                    return [42]
                with inference.early_turns(audio,APP,'turbo','CPU INT8',lambda a,b:0,locate=transient) as finish:
                    assert finish()==[42]
                assert len(failures)==2
    check_mapping()
    print("PASS long PCM mapping, constrained mode and serial recovery")
    lib=w.Library()
    def stop(lib):
        lib.stop()
        lib.worker.join(15)
        assert not lib.worker.is_alive()
    ids=[]
    try:
        lib.queue_state(dict(paused=True))
        assert lib.preferences()['language']=='en'
        assert lib.preferences()['processing']=='cuda'
        lib.preferences(dict(model='base.en',language='en',speakers=1,processing='quiet'))
        assert lib.preferences()['processing']=='quiet'
        for lang in ['it','sk']:
            options=dict(language=lang,detail='efficient',speakers=1,model='turbo',processing='balanced')
            lib.preferences(options)
            assert lib.preferences()['language']==lang
            payload=b'qa-placeholder'
            row=lib.import_recording('recording.wav',options,len(payload),lambda p:p.write_bytes(payload))
            key=row['id']
            ids.append(key)
            lib.cancel(key)
            retried=lib.retry(key,dict(model='turbo',speakers=2))
            assert retried['language']==lang
            flags=w.audio_flags({**retried,'_reviewMode':'assist'})
            assert '--assist' not in flags and flags[flags.index('--language')+1]==lang
            assert lib.get(key)['language']==lang
        demo=next(lib.get(item['id']) for item in lib.all() if item['kind']=='demo')
        for lang,txt in [('it','È già l’ora del caffè.'),('sk','Ďakujem, kôň a žltý dážď.'),('es','¿Qué pasó? ¡Sí!'),('fr','L’été à Noël.'),('de','Grüße, zwölf Jahre.'),('pt','João, coração e ação.'),('pl','Dziękuję, żółć.'),('cs','Příliš žluťoučký kůň.'),('nl','Eén café, twee ideeën.')]:
            sample=json.loads(json.dumps(demo))
            sample['language']=lang
            sample['segments'][0].update(text=txt)
            sample['segments'][0].pop('words',None)
            content=formats.export_transcript(sample,'json')
            restored=formats.load_transcript(content,'test.json')
            assert restored['language']==lang and restored['segments'][0]['text']==txt
            assert txt.encode() in formats.export_transcript(sample,'txt')
        print('PASS Unicode and portable JSON round trip')
        # Crash after copying bytes, before publishing the recording into the queue.
        for num in [1,2]:
            key=('%032x'%num)
            folder=w.PROJECTS/key;folder.mkdir()
            (folder/'recording.wav').write_bytes(b'data')
            with closing(lib.db()) as db, db:
                db.execute("INSERT INTO recording_imports VALUES (?,?,?,?,?,?)",(key,'qa','.wav',4,'turbo','0'))
                if num==2:db.execute("INSERT INTO recording_options VALUES (?,?,?)",(key,'it','efficient'))
    finally:stop(lib)
    lib=w.Library()
    try:
        assert lib.queue_state()['paused']
        assert [lib.get(i)['language'] for i in ids]==['it','sk']
        assert lib.get('%032x'%1)['language']=='en'
        assert lib.get('%032x'%2)['language']=='it'
        assert lib.preferences()['language']=='sk'
        with closing(lib.db()) as db:
            for table in ['recording_options','recording_imports']:
                assert db.execute('select count(*) from '+table).fetchone()[0]==0
    finally:stop(lib)
    print('PASS two languages queued together, retry, restart and recovery of both receipt formats')
with tempfile.TemporaryDirectory() as d:
    checks(Path(d))