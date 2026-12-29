"""Build the two Windows executables and reproducible single-file payload."""
import os, json, hashlib, struct, subprocess, zipfile, shutil, sys
from pathlib import Path
from recover import ROOT
from overlay import apply
HERE=ROOT/"infrastructure"
APP=ROOT/"recovered"
OUT=ROOT/"out"
EXE=OUT/"Threadmark-11.0.1-Setup.exe"
CSC=Path(os.environ['WINDIR'])/"Microsoft.NET/Framework64/v4.0.30319/csc.exe"
refs=['System.IO.Compression','System.Core','System','Microsoft.CSharp','System.Drawing','System.Windows.Forms','System.Web.Extensions']
def compile_cs(path,*sources,setup=False,console=False):
    args=[str(CSC),"/nologo","/optimize+","/codepage:65001","/platform:x64","/target:"+("exe" if console else "winexe"),
          "/win32icon:"+str(APP/"launcher/Threadmark.ico"),"/win32manifest:"+str(HERE/"desktop.manifest"),"/out:"+str(path)]
    if setup:args+=["/define:SETUP"]
    subprocess.run(args+["/r:"+i+".dll" for i in refs]+[str(HERE/i) for i in sources],check=True)
def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def inventory():
    return {p.relative_to(APP).as_posix():(p.stat().st_size,sha(p)) for p in sorted(APP.rglob("*")) if p.is_file() and '__pycache__' not in p.parts}
def pack():
    OUT.mkdir(exist_ok=True)
    apply(APP)
    files=['Shell.cs','SetupCore.cs','Desktop.cs']
    compile_cs(APP/"Threadmark.exe",*files)
    compile_cs(EXE,*files,setup=True)
    table=inventory()
    assert all(p=='runtime/site/certifi/cacert.pem' or not p.lower().endswith(('.pem','.key','.pfx','.sqlite3','.bundle')) for p in table)
    assert b'PRIVATE KEY' not in (APP/'runtime/site/certifi/cacert.pem').read_bytes()
    for path in table:
        if path.endswith(('.py','.js','.txt','.json','.cs','.ini')):
            data=(APP/path).read_bytes()
            if any(t in data for t in (b"-----BEGIN PRIVATE KEY-----",b"-----BEGIN OPENSSH PRIVATE KEY-----",b"-----BEGIN RSA PRIVATE KEY-----")):
                raise ValueError('Disallowed signing material')
    paths={'Threadmark.exe':APP/'Threadmark.exe',**{'App/'+k:APP/k for k in table}}
    index={'files':[dict(path=k,size=table[k.removeprefix('App/')][0],sha256=table[k.removeprefix('App/')][1]) for k in paths]}
    payload=ROOT/'staged.zip'
    with zipfile.ZipFile(payload,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        z.writestr('inventory.json',json.dumps(index,separators=(',',':')))
        for key,path in paths.items(): z.write(path,key)
    with EXE.open("ab") as f,payload.open("rb") as stream:
        shutil.copyfileobj(stream,f,1024*1024)
        f.write(struct.pack("<Q",payload.stat().st_size)+bytes.fromhex(sha(payload))+b'OWPACK01')
    payload.unlink()
    hashfile=EXE.with_suffix(".exe.sha256")
    hashfile.write_text(sha(EXE)+"  "+EXE.name+"\n",encoding="ascii")
    print("SETUP",len(paths),EXE.stat().st_size,sha(EXE),flush=True)
    return table
if __name__=='__main__':pack()
