"""Release-feed signer: signs only explicitly approved, hash-pinned deltas.
The secret is used only in this process and is never written into the repo.
"""
import hashlib
import json
import os
import re
from pathlib import Path
import subprocess
import tempfile
import time
from zipfile import ZipFile

PRODUCT = "Threadmark/windows-x64/preview-v1"
REPO_URL = "https://raw.githubusercontent.com/jlc12three-ship-it/Threadmark-Updates/main"
VERSION = r"(?:[1-9][0-9]{0,3})\.(?:0|[1-9][0-9]{0,3})(?:\.(?:[1-9][0-9]{0,3}))?"
HEX = r"[0-9a-f]{64}"

def version(s):
    if not isinstance(s, str) or not re.fullmatch(VERSION,s):
        raise ValueError("Invalid release version")
    return tuple(map(int, s.split("."))) + ((0,) if s.count(".")==1 else ())

def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def approved(root):
    """Fail closed before requesting signatures. Never extract or run a ZIP."""
    doc = json.loads((root/"release-index.json").read_bytes())
    if set(doc) != {"latest","approved"} or not isinstance(doc["approved"],list):
        raise ValueError("Invalid approval index")
    latest=doc["latest"]
    version(latest)
    seen=set()
    items=[]
    for item in doc["approved"]:
        if set(item)!={"base","version","size","sha256"}:
            raise ValueError("Invalid release row")
        base,target=item["base"],item["version"]
        if version(base)>=version(target) or version(target)>version(latest) or base in seen:
            raise ValueError("Invalid or duplicate upgrade")
        seen.add(base)
        if type(item["size"]) is not int or not 0<item["size"]<=100*1024**2 or not re.fullmatch(HEX,item["sha256"]):
            raise ValueError("Invalid approved size/hash")
        p=root/f"Threadmark-{target}-Update-from-{base}.zip"
        if not p.is_file() or p.is_symlink() or p.stat().st_size!=item["size"] or digest(p)!=item["sha256"]:
            raise ValueError("Package missing or does not match the approved hash")
        with ZipFile(p) as z:
            if len(z.infolist())>20001 or z.getinfo("manifest.json").file_size>6*1024**2:
                raise ValueError("Oversize or invalid manifest")
            meta=json.loads(z.read("manifest.json"))
            if (meta.get("product"),meta.get("base"),meta.get("version"))!=(PRODUCT,base,target):
                raise ValueError("Incompatible release manifest")
            if z.testzip():
                raise ValueError("Corrupt release ZIP")
        items.append(item)
    # Equal version is the client's deliberate no-update protocol. It never
    # downloads a package for the current version.
    index=root/"release-index.json"
    items.append(dict(base=latest,version=latest,size=index.stat().st_size,sha256=digest(index)))
    return items

def main(root=Path(".")):
    items=approved(root)
    pub=json.loads((root/"publisher.json").read_bytes())
    if set(pub)!={"url","publicKey"} or pub["url"]!=REPO_URL or not re.fullmatch(HEX,pub["publicKey"]):
        raise ValueError("Unexpected public feed configuration")
    # pop() prevents the signing secret from inheriting into other processes.
    key=os.environ.pop("THREADMARK_SIGNING_KEY",None)
    if not key:
        raise ValueError("Signing secret unavailable")
    expires=int(time.time())+30*86400
    with tempfile.TemporaryDirectory(prefix="threadmark-sign-") as tmp:
        t=Path(tmp)
        k=t/"key.pem"
        fd=os.open(k,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
        with os.fdopen(fd,"w") as f:
            f.write(key.rstrip()+"\n")
        del key
        der=subprocess.check_output(["openssl","pkey","-in",str(k),"-pubout","-outform","DER"])
        if len(der)!=44 or der[:12].hex()!="302a300506032b6570032100" or der[-32:].hex()!=pub["publicKey"]:
            raise ValueError("Signing key does not match the pinned verifier")
        notices={}
        for item in items:
            data=json.dumps(dict(product=PRODUCT,**item,expires=expires),separators=(",",":")).encode()
            msg=t/"msg";msg.write_bytes(data)
            sig=subprocess.check_output(["openssl","pkeyutl","-sign","-rawin","-inkey",str(k),"-in",str(msg)])
            if len(sig)!=64:
                raise ValueError("Unexpected signature")
            notices[f'from-{item["base"]}.release']=sig+data
        for name,data in notices.items():
            (root/name).write_bytes(data)
    print("Signed",len(items),"notices using approved release index.")

if __name__=="__main__":
    main()
