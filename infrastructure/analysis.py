"""Recreate the two local models from the exact upstream revisions used by 10.4."""
from pathlib import Path
import hashlib,os,shutil,subprocess,sys,tempfile,urllib.request,json,zipfile
from recover import ROOT,check
base=ROOT/'recovered'/'analysis_models'
repos={
'mini': ('sentence-transformers/all-MiniLM-L6-v2','1110a243fdf4706b3f48f1d95db1a4f5529b4d41','53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db'),
'reader': ('deepset/minilm-uncased-squad2','934656cdda79824eabf503ed56e15c01ddbdbe3f','240478c7251d5e55be35feb47177054b960259b9328af662ea3cee87ce9755a6')}
with zipfile.ZipFile(ROOT/'Threadmark-10.4-Update-from-10.3.zip') as z:
    expected=json.loads(z.read('manifest.json'))['files']
for name,(repo,rev,digest) in repos.items():
    with tempfile.TemporaryDirectory() as tmp:
        source=Path(tmp)/'original'
        source.mkdir()
        output=Path(tmp)/'out'
        for item in ('config.json','model.safetensors','tokenizer_config.json','vocab.txt','special_tokens_map.json','tokenizer.json'):
            try:
                urllib.request.urlretrieve('https://huggingface.co/'+repo+'/resolve/'+rev+'/'+item,source/item)
            except urllib.error.HTTPError as e:
                if e.code!=404 or item in ('config.json','model.safetensors','vocab.txt'):
                    raise
        with (source/'model.safetensors').open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=digest:
                raise ValueError("Wrong input "+name)
        env=dict(os.environ,HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",OMP_NUM_THREADS="2")
        cmd=([sys.executable,str(ROOT/'convert_reader.py'),str(source),str(output),str(Path(tmp)/'stage')] if name=='reader' else
             ['ct2-transformers-converter','--model',str(source),'--output_dir',str(output),'--quantization','int8'])
        subprocess.run(cmd,env=env,check=True)
        path=output/'model.bin'
        row=next(r for r in expected if r[0]=='analysis_models/'+name+'/model.bin')
        print('Converted',name,path.stat().st_size,hashlib.sha256(path.read_bytes()).hexdigest(),flush=True)
        if not check(path,row[1],row[2]):
            raise ValueError("Conversion mismatch "+name)
        shutil.copyfile(path,base/name/'model.bin')
