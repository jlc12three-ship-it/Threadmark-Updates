"""Real candidate pipeline comparison on held-out speech and speaker meetings."""
from pathlib import Path
import sys,os,time,json,tempfile,shutil
import numpy as np
ROOT=Path(__file__).resolve().parent;APP=Path.cwd()
sys.path[:0]=[str(ROOT.parent/'prior/speech'),str(APP/'engine'),str(APP),str(ROOT)]
from fixtures import DIR,FF,test_set,models
from measure import run,tokens,edits
from difflib import SequenceMatcher
from model_cache import prepare,installed
from rapid_install import FILES
def ready():
    models()
    path=prepare(APP/'models','rapid',1,lambda a,b:None)['rapid']
    assert installed(APP/'models','rapid')==path
    assert all((path/n).stat().st_size==size for n,(size,_) in FILES.items())
    print('PASS actual pinned Rapid archive provision and verified tensors',flush=True)

def compare(loc,lang,seconds,skip,n=0):
    test_set(loc,seconds,skip=skip)
    a,base=run('11.4 Turbo',loc=loc,lang=lang,n=n,flags=('--detail','efficient'))
    b,candidate=run('Rapid integrated',loc=loc,lang=lang,model='rapid',n=n,flags=('--detail','efficient'))
    def rows(doc):return [(t,w['start']) for s in doc['segments'] for w in s['words'] for t in tokens(w['text'])]
    aa,bb=rows(a),rows(b)
    match=SequenceMatcher(None,[x[0] for x in aa],[x[0] for x in bb],autojunk=False)
    errors=[abs(aa[i+k][1]-bb[j+k][1]) for i,j,num in match.get_matching_blocks() for k in range(num)]
    d=dict(locale=loc,baselineWER=base['wer'],rapidWER=candidate['wer'],baselineSpeed=base['speed'],rapidSpeed=candidate['speed'],
        speedup=round(candidate['speed']/base['speed'],2),matched=len(errors),
        medianTiming=round(float(np.median(errors)),3) if errors else None,
        p95Timing=round(float(np.quantile(errors,.95)),3) if errors else None,
        native=candidate['timings'].get('native_windows'),fallback=candidate['timings'].get('fallback_windows'),
        retries=candidate['timings'].get('alignment_retries'),gaps=candidate['timings'].get('gap_checks'))
    print('RAPID_COMPARE',json.dumps(d),flush=True)
    assert b['evidence']['language']==lang and b['evidence']['recognitionLanguage']=='automatic'
    assert b['evidence']['backend']=='CPU Rapid TDT'
    assert candidate['wer']<25 and candidate['words']>=.8*candidate['reference']
    assert candidate['speed']>1.
    return d

def meeting():
    from meeting_fixture import prepare
    from meeting_compare import matched_score
    words=prepare('ES2007a',DIR,'balanced')
    a,base=run('11.4 Turbo',loc='meeting',flags=('--detail','efficient'))
    b,candidate=run('Rapid integrated',loc='meeting',model='rapid',flags=('--detail','efficient'))
    x,y=matched_score(a,words),matched_score(b,words)
    print('RAPID_MEETING',json.dumps(dict(baseWER=base['wer'],rapidWER=candidate['wer'],
        baseSpeed=base['speed'],rapidSpeed=candidate['speed'],baseVoice=x,rapidVoice=y,timings=candidate['timings'])),flush=True)
    assert candidate['words']>=.7*candidate['reference'] and candidate['wer']<50

def queue():
    # A real 20-minute queue job (not just decoder inference) with import,
    # playback rendering, speaker localisation, final checks and commit.
    loc='en_us';test_set(loc,1200,skip=2)
    sample=DIR/(loc+'.wav')
    ref=tokens((DIR/(loc+'.txt')).read_text(encoding='utf8'))
    with tempfile.TemporaryDirectory() as tmp:
        os.environ.update(THREADMARK_HOME=tmp,FFMPEG=str(FF),HF_HUB_OFFLINE='1',
            OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',TOKENIZERS_PARALLELISM='false')
        import workspace
        lib=workspace.Library()
        try:
            opts=dict(model='rapid',language='en',speakers=0,detail='efficient',processing='balanced')
            start=time.monotonic()
            row=lib.import_recording(sample.name,opts,sample.stat().st_size,lambda p:shutil.copyfile(sample,p))
            last=0
            while True:
                data=lib.metadata(row['id']);now=time.monotonic()
                if data['status'] not in ('queued','working'):break
                if now-last>=30:print('QUEUE',round(now-start,1),data['stage'],flush=True);last=now
                if now-start>1500:raise TimeoutError('queue exceeded time limit')
                time.sleep(.5)
            doc=lib.get(row['id']);wall=time.monotonic()-start
            assert doc['status']=='ready',doc['stage']
            assert doc['model']=='rapid' and doc['evidence']['backend']=='CPU Rapid TDT'
            assert doc['audio'] and doc['duration']>=1200
            assert all(0<=w['start']<=w['end']<=doc['duration']+.05 for s in doc['segments'] for w in s['words'])
            predicted=tokens(' '.join(s['text'] for s in doc['segments']))
            wer=100*edits(ref,predicted)/len(ref)
            print('RAPID_QUEUE',json.dumps(dict(audio=doc['duration'],wall=round(wall,3),speed=round(doc['duration']/wall,3),
                wer=round(wer,2),words=len(predicted),reference=len(ref),labels=len({s['speaker'] for s in doc['segments']}),
                timings=doc['evidence']['timings'])),flush=True)
            assert wer<20 and doc['duration']/wall>=2
        finally:
            lib.stop();lib.worker.join(20)

if __name__=='__main__':
    ready()
    group=os.getenv('QA_CASE','en')
    if group=='en':
        compare('en_us','en',180,12)
        compare('en_us','en',130,43,n=1)
    elif group=='multi':
        for loc,lang in [('it_it','it'),('sk_sk','sk'),('de_de','de')]:
            compare(loc,lang,85,29,n=1)
    elif group=='more':
        for loc,lang in [('es_419','es'),('fr_fr','fr'),('pt_br','pt')]:
            compare(loc,lang,80,30,n=1)
    elif group=='meeting':meeting()
    else:queue()
