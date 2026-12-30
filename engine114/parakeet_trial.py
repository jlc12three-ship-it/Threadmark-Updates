"""Benchmark a multilingual FastConformer TDT backend using the shipped sherpa runtime.

Only public model weights and public evaluation speech. No upload of audio,
recognition text, token strings or weights. Archive pin is the publisher's
release SHA-256. The model has separate native decode and alignment outputs.
"""
from pathlib import Path
import sys,os,json,hashlib,tarfile,urllib.request,shutil,time,wave,tempfile,math
import numpy as np
from difflib import SequenceMatcher
APP=Path.cwd();ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT.parent/'prior/speech'),str(APP/'engine'),str(APP)]
from fixtures import DIR,test_set,models
from measure import run,tokens,edits
from audit_speech import detect_speech,pad_speech,speech_gaps
from transcription_overlap import window_plan,join_windows
import sherpa_onnx
ARCHIVE='sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8.tar.bz2'
SHA='45894326b0394a80b928be7f80dad937e94275acd0ebbd8de356c95f4d539f9d'
URL='https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/'+ARCHIVE
FILES=('encoder.int8.onnx','decoder.int8.onnx','joiner.int8.onnx','tokens.txt','encoder.int8.weights')

def provision(folder):
    folder.mkdir(exist_ok=True)
    archive=folder/ARCHIVE
    for delay in (0,5,10):
        time.sleep(delay)
        try:
            with urllib.request.urlopen(URL,timeout=100) as r,archive.open('wb') as f:shutil.copyfileobj(r,f)
            break
        except OSError:
            if delay==10:raise
    with archive.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==SHA
    with tarfile.open(archive,'r:bz2') as z:
        found=set()
        for m in z:
            name=Path(m.name).name
            if name not in FILES:continue
            assert m.isfile() and name not in found and 0<m.size<1500*1024**2
            with z.extractfile(m) as inp,(folder/name).open('wb') as out:shutil.copyfileobj(inp,out)
            found.add(name)
        assert found==set(FILES),found
    archive.unlink()
    for name in FILES:
        p=folder/name
        with p.open('rb') as f:print('PARAKEET_MODEL', name,p.stat().st_size,hashlib.file_digest(f,'sha256').hexdigest(),flush=True)
    return folder

def recognizer(folder,threads=4):
    enc,dec,join,tok=[str(folder/n) for n in FILES[:4]]
    return sherpa_onnx.OfflineRecognizer.from_transducer(encoder=enc,decoder=dec,joiner=join,tokens=tok,
        num_threads=threads,model_type="nemo_transducer",feature_dim=128,decoding_method="greedy_search",provider="cpu")

def aligned(result,seconds,offset):
    import re,unicodedata
    tok=list(result.tokens); starts=list(result.timestamps)
    duration=list(getattr(result,"durations",[])); logp=list(getattr(result,"ys_log_probs",[]))
    def fail(reason,**info):
        print('ALIGNMENT_VETO',json.dumps(dict(reason=reason,count=len(tok),**info)),flush=True)
        return [],False
    if len(tok)!=len(starts) or not tok:return fail("empty-or-size")
    if len(duration)!=len(tok):duration=[0.]*len(tok)
    # Match serialized lexical text, allow only Unicode-equivalent forms.
    strs=[t.replace('▁',' ') for t in tok]
    joined=''.join(strs)
    normal=lambda text:tokens(unicodedata.normalize('NFKC',text))
    if normal(joined)!=normal(result.text):
        a,b=normal(joined),normal(result.text)
        return fail("token-text",joinedWords=len(a),textWords=len(b),edits=edits(a,b))
    char_token=[]
    for i,t in enumerate(strs):char_token.extend([i]*len(t))
    groups=[]
    # Some tokenizers put punctuation after a standalone whitespace token.
    # Keep each visible text chunk and coalesce words that actually share
    # the same token time rather than invent separate word boundaries.
    for m in re.finditer(r'\S+',joined):
        ids=sorted(set(char_token[m.start():m.end()]))
        if groups and ids[0]==groups[-1][2][-1]:
            a,_,old=groups.pop()
            groups.append((a,m.end(),sorted(set(old+ids))))
        else:groups.append((m.start(),m.end(),ids))
    rows=[]
    for j,(left,right,g) in enumerate(groups):
        text=joined[left:right].strip()
        if not all(math.isfinite(starts[i]) and math.isfinite(duration[i]) for i in g):return fail("nonfinite")
        a=max(0,starts[g[0]])
        if a>seconds:
            if a>seconds+.16:return fail("overrun",overrun=round(a-seconds,3))
            a=max(0,seconds-.01)
        b=max(starts[i]+duration[i] for i in g)
        next_start=starts[groups[j+1][2][0]] if j+1<len(groups) else seconds
        if next_start<a-.02:return fail("reverse",delta=round(next_start-a,3))
        b=min(seconds,max(a,next_start),max(b,a+.04))
        if b<a:return fail("end-before-start",delta=round(a-b,3))
        if b-a>3.5:return fail("stretched",length=round(b-a,3))
        confidence=float(np.exp(np.mean([min(0,logp[i]) for i in g]))) if len(logp)==len(tok) else 0.
        rows.append(dict(text=(' ' if rows else '')+text,start=round(offset+a,3),end=round(offset+b,3),
            probability=round(confidence,3)))
    if normal(''.join(w['text'] for w in rows))!=normal(result.text):return fail("reconstruction")
    return rows,bool(rows)

def screen(model,audio,window):
    live=detect_speech(audio,padding=0);speech=pad_speech(live,len(audio)/16000)
    rows=[];pending=[];prev=None;valid=total=0;maxgap=0
    # Original overlap policy, flexible 24s/30s/45s/60s independent
    # dynamic acoustic contexts. No recognition of artificial silence.
    duration=len(audio)/16000;start=0.
    while start<duration:
        end=min(duration,start+window)
        chunk=[]
        if any(a<end and b>start for a,b in speech):
            stream=model.create_stream()
            stream.accept_waveform(16000,audio[round(start*16000):round(end*16000)])
            model.decode_stream(stream)
            result=stream.result
            total+=1
            chunk,okay=aligned(result,end-start,start)
            valid+=okay
            if total==1:
                print('PARAKEET_ALIGNMENT',json.dumps(dict(tokens=len(result.tokens),timestamps=len(result.timestamps),
                    durations=len(getattr(result,'durations',[])),confidence=len(getattr(result,'ys_log_probs',[])),matched=okay,
                    tokenSpace=any(t.startswith((' ','▁')) for t in result.tokens))),flush=True)
            if not okay:
                return [],valid,total,0
        if prev is not None:
            before,pending,_=join_windows(pending,chunk,start,prev,live)
            rows.extend(before)
        else:pending=chunk
        if end>=duration:rows.extend(pending);break
        prev=end
        start+=window-5
        if duration-start<7.5:start=duration-17
    return rows,valid,total,len(speech_gaps(rows,live))

def compare(model,loc,lang,sec,skip):
    test_set(loc,sec,skip=skip)
    control,stats=run('released CT2',loc=loc,lang=lang,flags=('--detail','efficient'),n=1)
    with wave.open(str(DIR/(loc+'.wav')),'rb') as f:
        x=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype('f4')/32768
    ref=tokens((DIR/(loc+'.txt')).read_text(encoding='utf8'))
    base=[(t,w['start']) for s in control['segments'] for w in s['words'] for t in tokens(w['text'])]
    for width in [30,60]:
        started=time.monotonic()
        words,valid,total,gaps=screen(model,x,width)
        elapsed=time.monotonic()-started
        if not words:
            print('PARAKEET_FAIL',loc,width,valid,total,flush=True);continue
        pred=[(t,w['start']) for w in words for t in tokens(w['text'])]
        match=SequenceMatcher(None,[w[0] for w in base],[w[0] for w in pred],autojunk=False)
        diffs=[abs(base[i+k][1]-pred[j+k][1]) for i,j,n in match.get_matching_blocks() for k in range(n)]
        print('PARAKEET_BENCHMARK',json.dumps(dict(locale=loc,window=width,audio=len(x)/16000,
            wall=round(elapsed,3),rtf=round(len(x)/16000/elapsed,3),baselineSpeed=stats['speed'],baselineWER=stats['wer'],
            wer=round(100*edits(ref,[w[0] for w in pred])/len(ref),2),validWindows=valid,windows=total,
            speechGaps=gaps,matchedTiming=len(diffs),medianTiming=round(float(np.median(diffs)),3) if diffs else None,
            p95Timing=round(float(np.quantile(diffs,.95)),3) if diffs else None,
            meanConfidence=round(float(np.mean([w['probability'] for w in words])),3))),flush=True)

if __name__=='__main__':
    models()
    start=time.monotonic()
    folder=provision((APP.parent.parent/'parakeet').resolve())
    loaded=time.monotonic()
    model=recognizer(folder)
    print('PARAKEET_READY',round(loaded-start,2),'download and verify',round(time.monotonic()-loaded,2),'load',flush=True)
    group=os.getenv('QA_CASE','en')
    cases=[('en_us','en',180,12),('en_us','en',130,43)] if group=='en' else [('it_it','it',90,31),('sk_sk','sk',95,32),('de_de','de',90,19)]
    # German support in the released 11.3 worker is not yet enabled;
    # language group has the tested profile-only overlay.
    for loc,lang,seconds,skip in cases:compare(model,loc,lang,seconds,skip)
