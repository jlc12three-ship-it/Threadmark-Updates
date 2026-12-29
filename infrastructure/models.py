"""Fetch only the model groups already shipped with the 10.4 desktop release."""
import json,sys,os,hashlib,zipfile,concurrent.futures as cf
from pathlib import Path
from recover import check,ROOT
APP=ROOT/'recovered'
sys.path.insert(0,str(APP/"engine"))
import model_cache
def install(row):
    name,size,sha,_=row
    _,group,file=name.split("/")
    spec=model_cache.MANIFEST[group][file]
    path=APP/name
    if not check(path,size,sha):
        model_cache.install(path,spec,lambda _:None)
    if not check(path,size,sha):
        raise RuntimeError("Model validation failed "+name)
    print("Verified",name,flush=True)
with zipfile.ZipFile(ROOT/'Threadmark-10.4-Update-from-10.3.zip') as z:
    rows=json.loads(z.read("manifest.json"))["files"]
with cf.ThreadPoolExecutor(max_workers=3) as pool:
    list(pool.map(install,[r for r in rows if r[0].startswith("models/")]))
