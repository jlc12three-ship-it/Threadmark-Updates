"""Qualify a separate local quantised Whisper implementation on Windows CPU.

Official whisper.cpp v1.9.6-linked b5907 assets only. Transcription is
local, public evaluation audio; no recording or decoded text leaves CI.
No product changes are made by this screen.
"""
import hashlib, json, os, shutil, subprocess, sys, tempfile, time, urllib.request, zipfile
from pathlib import Path
from difflib import SequenceMatcher
import numpy as np
APP=Path.cwd()
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'prior/speech'))
from fixtures import DIR,test_set,models
from measure import run,tokens,edits
BASE="https://github.com/ggml-org/whisper.cpp/releases/download/b5907/"
ASSETS={
    "cpu":("whisper-bin-x64.zip","ecca07b277d943e9b9f4712856a144b857271a6b333104e511e1988e80db582b"),
    "blas":("whisper-blas-bin-x64.zip","98a4691eb23a3a2afe91b0773bea5b2b4bcd5e7432a49e588724e84268711f11"),
}
MODEL_URL="https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q5_0.bin"
MODEL_SHA1="e050f7970618a659205450ad97eb95a18d69c9ee"

def fetch(url,path,hash_value,algorithm):
    for delay in (0,4,10):
        time.sleep(delay)
        try:
            with urllib.request.urlopen(url,timeout=120) as r,path.open('wb') as f:
                shutil.copyfileobj(r,f)
            with path.open('rb') as f:actual=hashlib.file_digest(f,algorithm).hexdigest()
            if actual!=hash_value:raise ValueError("Pinned artifact checksum mismatch")
            with path.open('rb') as f:print('Verified',path.name,'sha256',hashlib.file_digest(f,'sha256').hexdigest(),flush=True)
            return
        except OSError:
            if delay==10:raise

def provision(dest):
    dest.mkdir(exist_ok=True)
    model=dest/'turbo-q5.bin'
    fetch(MODEL_URL,model,MODEL_SHA1,'sha1')
    binaries={}
    for name,(asset,digest) in ASSETS.items():
        f=dest/asset;fetch(BASE+asset,f,digest,'sha256')
        location=dest/name;location.mkdir(exist_ok=True)
        with zipfile.ZipFile(f) as archive:
            for member in archive.namelist():
                assert (location/member).resolve().is_relative_to(location.resolve())
            archive.extractall(location)
        matches=list(location.rglob('whisper-cli.exe'))
        assert len(matches)==1
        binaries[name]=matches[0]
    return model,binaries

def token_words(data,duration,dtw):
    words=[]
    for segment in data['transcription']:
        text=segment['text']
        lexical=[t for t in segment.get('tokens',[]) if 0<=t['id']<50257]
        if tokens(''.join(t['text'] for t in lexical))!=tokens(text):
            # Exact token text must match the visible segment. Never
            # fabricate intervals for missing or malformed token data.
            continue
        group=[]
        for tok in lexical:
            if tok['text'][:1].isspace() and group:
                words.append((group,segment));group=[]
            group.append(tok)
        if group:words.append((group,segment))
    timed=[]
    for i,(group,segment) in enumerate(words):
        text=''.join(t['text'] for t in group).strip()
        parts=tokens(text)
        if len(parts)!=1:continue
        if dtw:
            ts=[float(t['t_dtw'])/100 for t in group if t.get('t_dtw',-1)>=0]
            if not ts:continue
            start=ts[0]
            if i+1<len(words) and words[i+1][1] is segment:
                nxt=words[i+1][0][0].get('t_dtw',-1)
                if nxt<0:continue
                end=float(nxt)/100
            else:end=float(segment['offsets']['to'])/1000
        else:
            if not all('offsets' in t for t in group):continue
            start=group[0]['offsets']['from']/1000
            end=group[-1]['offsets']['to']/1000
        if 0<=start<=end<=duration+.05:
            timed.append((parts[0],start,end))
    return timed

def trial(exe,model,locale,lang,control,dtw=True):
    sample=DIR/(locale+'.wav')
    import wave
    with wave.open(str(sample),'rb') as f:duration=f.getnframes()/f.getframerate()
    ref=tokens((DIR/(locale+'.txt')).read_text(encoding='utf8'))
    with tempfile.TemporaryDirectory() as tmp:
        output=Path(tmp)/'result'
        cmd=[str(exe),'-m',str(model),'-f',str(sample),'-l',lang,'-t','4','-ng','-bs','2','-bo','2','-mc','0','-ojf','-of',str(output)]
        if dtw:cmd+=['-nfa','-dtw','large.v3.turbo']
        started=time.perf_counter()
        result=subprocess.run(cmd,cwd=exe.parent,env=dict(os.environ,PATH=str(exe.parent)+os.pathsep+os.environ['PATH']),capture_output=True,timeout=900)
        elapsed=time.perf_counter()-started
        if result.returncode or not output.with_suffix('.json').is_file():
            print('CPP_FAILURE',exe.parent.name,'status',result.returncode,
                  result.stderr.decode(errors='ignore')[-300:],flush=True)
            return None
        data=json.loads(output.with_suffix('.json').read_bytes())
        assert data['result']['language']==lang and not data['params']['translate']
        predicted=tokens(' '.join(x['text'] for x in data['transcription']))
        wer=round(100*edits(ref,predicted)/len(ref),2)
        timed=token_words(data,duration,dtw)
        baseline=[(token,w['start'],w['end']) for s in control['segments'] for w in s['words'] for token in tokens(w['text'])]
        match=SequenceMatcher(None,[w[0] for w in baseline],[w[0] for w in timed],autojunk=False)
        errors=[abs(baseline[i+k][1]-timed[j+k][1]) for i,j,n in match.get_matching_blocks() for k in range(n)]
        timing=[s for s in result.stderr.decode(errors='ignore').splitlines() if 'print_timings:' in s and 'time' in s]
        summary=dict(runtime=exe.parent.parent.name,dtw=dtw,locale=locale,audio=duration,seconds=round(elapsed,2),speed=round(duration/elapsed,3),
            wer=wer,words=len(predicted),reference=len(ref),timedWords=len(timed),matchedTiming=len(errors),
            medianTiming=round(float(np.median(errors)),3) if errors else None,
            p95Timing=round(float(np.quantile(errors,.95)),3) if errors else None,
            stretched=sum(b-a>1.8 for _,a,b in timed))
        print('CPP_BENCHMARK',json.dumps(summary),flush=True)
        print('CPP_TIMING',timing[-10:],flush=True)
        return summary

if __name__=='__main__':
    models()
    model,bins=provision((APP.parent.parent/'cpp_runtime').resolve())
    test_set('en_us',150,skip=43)
    base,row=run('released CT2 control',loc='en_us',flags=('--detail','efficient'))
    # Same public recording and host. CPU vs BLAS, alignment vs faster
    # heuristic token times. Do not conflate recognition-only with total.
    for name,exe in bins.items():
        trial(exe,model,'en_us','en',base,dtw=True)
    trial(bins['cpu'],model,'en_us','en',base,dtw=False)
    test_set('sk_sk',85,skip=29)
    base,row=run('released Slovak CT2 control',loc='sk_sk',lang='sk',flags=('--detail','efficient'))
    trial(bins['cpu'],model,'sk_sk','sk',base,dtw=True)
