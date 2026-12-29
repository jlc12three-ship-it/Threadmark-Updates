"""Build the 11.1 Windows candidate using only the existing signed-feed tooling.
CI inputs are the pinned SHA-256 11.0.1 installer and immutable infrastructure checkout.
No speech test material or downloaded models may enter the application directory.
"""
from pathlib import Path
import os,sys,json,shutil,zipfile,subprocess,tempfile,hashlib
from improve import apply
ROOT=Path(__file__).resolve().parent.parent
HERE=ROOT/'infrastructure'
ORIGINAL=ROOT/'baseline/App'
APP=ROOT/'recovered'
OUT=ROOT/'out'
BASE="11.0.1"
TARGET="11.1"
assert os.environ.get("GITHUB_ACTIONS")=="true" and os.name=="nt"
def toolchain():
    shutil.copytree(ROOT/'toolbox/infrastructure',HERE)
    def fix(name,old,new):
        path=HERE/name
        source=path.read_text(encoding='utf8')
        if old not in source:raise ValueError(name)
        path.write_text(source.replace(old,new),encoding="utf8",newline="\n")
    fix('build.py','    apply(APP)','    # Already applied to the exact installer payload.')
    fix('build.py','Threadmark-11.0.1-Setup.exe','Threadmark-11.1-Setup.exe')
    fix('desktop.manifest','11.0.1.0','11.1.0.0')
    fix('Desktop.cs','11.0.1.0','11.1.0.0')
    fix('SetupCore.cs','DisplayVersion = "11.0.1"','DisplayVersion = "11.1"')
    # Only the synthetic upgrade/recovery cycle uses the next-version placeholder.
    fix('verify.py','11.0.2.0','11.1.1.0')
    fix('verify.py','11.0.1.0','11.1.0.0')
    fix('verify.py',"'11.0.1'","'11.1'")
    fix('verify.py','    from delta import create\n    create(table)','    return table')
    fix('cycle.py','11.0.2','11.1.1')
    fix('cycle.py','11.0.1','11.1')
    fix('gui_verify.py','11.0.1','11.1')
    fix('gui_verify.py',"'dist/Threadmark-","'out/Threadmark-")
    sys.path.insert(0,str(HERE))
def delta(table):
    from build import sha
    with zipfile.ZipFile(ROOT/'Threadmark-11.0.1-Update-from-10.4.zip') as z:
        manifest=json.loads(z.read('manifest.json'))
    old={k:(n,h) for k,n,h,_ in manifest['files']}
    expected={f['path'][4:]:(f['size'],f['sha256']) for f in json.loads(
        (ROOT/'baseline/inventory.json').read_bytes())['files'] if f['path'].startswith('App/')}
    assert expected==old
    assert set(table)==set(old)|{'engine/speech_language.py'}
    assert all(table[k]==old[k] for k in old if k.startswith(('runtime/','models/','analysis_models/','engine/assets/')))
    assert all(table[k]==old[k] for k in ['gate.py','desktop_updates.py','update_package.py','update_feed.py','publisher.json'])
    archive=OUT/f'Threadmark-{TARGET}-Update-from-{BASE}.zip'
    rows=[]
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=8) as pack:
        for path,(size,h) in sorted(table.items()):
            changed=old.get(path)!=(size,h)
            if changed:pack.write(APP/path,'changes/'+path)
            rows.append([path,size,h,changed])
        pack.writestr('manifest.json',json.dumps(dict(product=manifest['product'],base=BASE,version=TARGET,files=rows),separators=(',',':')))
    assert archive.stat().st_size < 2000000
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        dest=Path(tmp)/'new'
        script="""from pathlib import Path
import sys
from desktop_updates import probe
from update_package import materialise
materialise(Path.cwd(), Path(sys.argv[1]),Path(sys.argv[2]),"11.0.1","11.1",probe)
"""
        subprocess.run([ORIGINAL/'runtime/python.exe','-B','-X','utf8','-c',script,archive,dest],cwd=ORIGINAL,timeout=440,check=True)
        assert all((dest/name).stat().st_size==size and sha(dest/name)==h for name,(size,h) in table.items())
    meta=dict(base=BASE,version=TARGET,size=archive.stat().st_size,sha256=sha(archive))
    (OUT/'delta.json').write_text(json.dumps(meta),encoding='utf8')
    print('DELTA', json.dumps(meta),sum(row[-1] for row in rows),'files changed. Full upgrade and launch probe passed',flush=True)
def build():
    toolchain()
    shutil.copytree(ORIGINAL,APP)
    apply(APP)
    import verify,gui_verify
    from build import sha,EXE
    table=verify.main()
    delta(table)
    os.environ['EXPECTED_SETUP']=sha(EXE)
    gui_verify.main()
    print("PASS clean GUI setup and recovery on Windows")
    # Run the actual shipped diagnostic after packaging so scratch files cannot ship.
    subprocess.run([APP/'runtime/python.exe','-B','-X','utf8','desktop_check.py'],cwd=APP,timeout=480,check=True,
        env=dict(os.environ,FFMPEG=str(next((APP/'runtime/site/imageio_ffmpeg/binaries').glob('ffmpeg*.exe')))))
    print('PASS bundled offline demo and processing dependencies',flush=True)
if __name__=='__main__':build()