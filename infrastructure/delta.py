"""Build the authorised 10.4 to 11.0.1 delta and test the original update reader."""
from pathlib import Path
import json,os,hashlib,subprocess,tempfile,zipfile,sys,shutil
from build import ROOT,APP,OUT,sha,inventory
def create(table):
    with zipfile.ZipFile(ROOT/'Threadmark-10.4-Update-from-10.3.zip') as z:
        old=json.loads(z.read("manifest.json"))
    base={k:(n,h) for k,n,h,_ in old['files']}
    delta=OUT/'Threadmark-11.0.1-Update-from-10.4.zip'
    rows=[]
    with zipfile.ZipFile(delta,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=8) as pack:
        for k,(size,digest) in sorted(table.items()):
            changed=(size,digest)!=base.get(k)
            if changed:
                if k.startswith(('analysis_models/','models/','engine/assets/')):raise ValueError("Unexpected model change")
                pack.write(APP/k,'changes/'+k)
            rows.append([k,size,digest,changed])
        pack.writestr("manifest.json",json.dumps(dict(product=old["product"],base="10.4",version="11.0.1",files=rows),separators=(',',':')))
    assert delta.stat().st_size<6*1024*1024
    assert table['update_package.py']==base['update_package.py']
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        stage=Path(tmp)/"restored"
        test='from pathlib import Path;import sys;from update_package import materialise;from desktop_updates import probe;materialise(Path.cwd(),Path(sys.argv[1]),Path(sys.argv[2]),"10.4","11.0.1",probe)'
        subprocess.run([APP/'runtime/python.exe','-X','utf8','-B','-c',test,delta,stage],cwd=APP,check=True,timeout=420)
        assert all(sha(stage/path)==expected for path,(_,expected) in table.items())
    info=dict(base="10.4",version="11.0.1",size=delta.stat().st_size,sha256=sha(delta))
    print("DELTA",json.dumps(info),sum(v[-1] for v in rows),"changed files. Full materialisation verified",flush=True)
    (OUT/'delta.json').write_text(json.dumps(info),encoding="utf8")
