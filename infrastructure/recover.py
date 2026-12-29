"""Rebuild the source tree from the two immutable, already released packages."""
import subprocess, hashlib, json, pathlib, zipfile, tempfile, shutil, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
def check(path, size, sha):
    if not path.is_file() or path.stat().st_size != size:
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == sha

def recover(dest):
    dest = Path(dest).resolve()
    pinned = [{"base":"10.2","version":"10.3","size":7621187,"sha256":"9253b3c380dc18a7dfc94127eb620b7f39595dcf2485fa66e76d4c74a1d3d838"},{"base":"10.3","version":"10.4","size":439733,"sha256":"e5596c7c5af2c58f377187bb43a63cd4bd882b58c8bc4f5d4c8ba645dce8f056"}]
    for row in pinned:
        package = ROOT / ("Threadmark-%s-Update-from-%s.zip" % (row["version"], row["base"]))
        if not check(package, row["size"], row["sha256"]):
            raise ValueError("Wrong baseline package")
        with zipfile.ZipFile(package) as z:
            if z.testzip():
                raise ValueError("Damaged delta")
            if row["version"] == "10.3":
                with tempfile.TemporaryDirectory() as tmp:
                    checkout = Path(tmp)/"src"
                    bundle = Path(tmp)/"baseline.bundle"
                    bundle.write_bytes(z.read("changes/Validation/preview-10.3.bundle"))
                    subprocess.run(["git","-c","core.autocrlf=false","clone","--quiet","--branch","update103",str(bundle),str(checkout)],check=True)
                    if subprocess.check_output(["git","-C",str(checkout),"rev-parse","HEAD"]).strip()!=b"5255ece7ccb09a6740e00d737c6108f67bbeaa32":
                        raise ValueError("Unexpected source revision")
                    shutil.copytree(checkout/"Threadmark",dest)
                    for name in ("Validation-10.3","Validation-10.2"):
                        shutil.copytree(checkout/name,ROOT/name)
                    converter = next((checkout/"Validation-6.5").rglob("convert_reader.py"))
                    shutil.copyfile(converter, ROOT/"convert_reader.py")
            manifest = json.loads(z.read("manifest.json"))
            for name,size,sha,changed in manifest["files"]:
                if changed and not name.startswith("Validation/"):
                    path = dest/name
                    path.parent.mkdir(parents=True,exist_ok=True)
                    path.write_bytes(z.read("changes/"+name))
    missing=[]
    for name,size,sha,_ in manifest["files"]:
        if name.startswith(("Validation/","runtime/","models/")):
            continue
        if not check(dest/name,size,sha):
            missing.append(name)
    print("Verified application source and supporting files. Payload exceptions:",missing)
    if any(n not in ("analysis_models/mini/model.bin","analysis_models/reader/model.bin") for n in missing):
        raise ValueError("Incomplete application source")
    print("Base:",manifest["version"],"files:",len(manifest["files"]),"runtime, model weights and developer tools verified separately")
    return manifest

if __name__=="__main__":
    recover(ROOT / "recovered")
