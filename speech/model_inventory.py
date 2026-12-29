"""Verify the size and hash of the optional multilingual Small model for evaluation."""
import urllib.request as http
from pathlib import Path
import hashlib, re, json
name='Systran/faster-whisper-small'
with http.urlopen('https://huggingface.co/api/models/'+name,timeout=60) as r:meta=json.load(r)
sha=meta['sha']
assert re.fullmatch('[a-f0-9]{40}',sha)
root='https://huggingface.co/'+name+'/resolve/'+sha+'/'
out={}
for row in meta['siblings']:
    f=row['rfilename']
    if f not in {'config.json','tokenizer.json','vocabulary.json','vocabulary.txt','model.bin','preprocessor_config.json'}:continue
    h=hashlib.sha256();n=0
    with http.urlopen(root+f,timeout=90) as r:
        assert r.geturl().startswith('https://')
        while block:=r.read(1024*1024):
            h.update(block);n+=len(block)
            assert n<500000000
    out[f]=dict(url=root+f,sha256=h.hexdigest(),size=n)
print("MODEL "+json.dumps(out))