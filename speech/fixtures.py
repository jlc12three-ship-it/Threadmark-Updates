"""Test material only. Do not ship recordings, transcripts or downloads.
Google FLEURS, Conneau et al. 2022, CC BY 4.0.
https://huggingface.co/datasets/google/fleurs
https://creativecommons.org/licenses/by/4.0/
This check resamples and concatenates selected dev utterances locally.
"""
import os, sys, time, tarfile, tempfile, json, hashlib, subprocess, urllib.request, re
from pathlib import Path
APP=Path.cwd()
DIR=APP.parent.parent/'samples'
DIR.mkdir(exist_ok=True)
FF=next((APP/'runtime/site/imageio_ffmpeg/binaries').glob('ffmpeg*.exe'))
PIN='4683b04af03d2d9549064c7d72060a9a94bb6046'
URL='https://huggingface.co/datasets/google/fleurs/resolve/'+PIN+'/data/'
def test_set(locale,seconds,skip=0):
    prefix=URL+locale+'/'
    with urllib.request.urlopen(prefix+'dev.tsv',timeout=80) as response:
        rows={r[1]:r for line in response if len(r:=line.decode('utf8').strip().split('\t'))==7}
    assert rows
    seen=set()
    pcm=bytearray()
    text=[]
    with urllib.request.urlopen(prefix+'audio/dev.tar.gz',timeout=80) as response:
        with tarfile.open(fileobj=response,mode='r|gz') as z:
            for m in z:
                row=rows.get(m.name.rsplit('/',1)[-1])
                if not row or row[0] in seen or not m.isfile() or not 0<m.size<3000000:continue
                seen.add(row[0])
                if len(seen)<=skip:continue
                samples=subprocess.check_output([FF,'-nostdin','-v','error','-protocol_whitelist','pipe','-f','wav','-i','pipe:0','-map','0:a:0','-ar','16000','-ac','1','-f','s16le','-'],input=z.extractfile(m).read(),timeout=20)
                assert samples
                pcm.extend(samples)
                text.append(row[3])
                if len(pcm)>=seconds*32000:break
    assert len(pcm)>=seconds*32000
    import wave
    with wave.open(str(DIR/(locale+'.wav')),'wb') as dest:
        dest.setparams((1,2,16000,0,'NONE','not compressed'))
        dest.writeframes(pcm)
    (DIR/(locale+'.txt')).write_text(' '.join(text),encoding='utf8')
    print('TEST SET',locale,len(text),round(len(pcm)/32000,2),hashlib.sha256(pcm).hexdigest(),flush=True)
def models():
    sys.path.insert(0,str(APP/'engine'))
    import model_cache
    start=time.monotonic()
    model_cache.prepare(APP/'models','turbo',1,lambda *a:None)
    print('Verified released Turbo model in',round(time.monotonic()-start,1),'seconds',flush=True)
if __name__=='__main__':
    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        jobs=[pool.submit(models)]+[pool.submit(test_set,loc,secs) for loc,secs in [('en_us',210),('it_it',56),('sk_sk',56)]]
        for job in jobs:job.result()