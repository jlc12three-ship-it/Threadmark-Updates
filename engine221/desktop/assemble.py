"""Package only the optional preview component; no audio, fixtures or models."""
from pathlib import Path
import ast, hashlib, json, shutil, subprocess, sys, zipfile
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).parent
DIRS=('engine123','engine122','engine121','engine120','engine119','engine118','engine114','prior/speech')

def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def imports(source):
    tree=ast.parse(source)
    # Not the script's benchmark main. Local imports of used helper
    # functions are still discovered. Only first-party .py files copied.
    body=[x for x in tree.body if not (isinstance(x,ast.If) and '__name__' in ast.unparse(x.test))]
    for node in ast.walk(ast.Module(body=body,type_ignores=[])):
        if isinstance(node,ast.Import):
            yield from (n.name.split('.')[0] for n in node.names)
        elif isinstance(node,ast.ImportFrom) and node.level==0 and node.module:
            yield node.module.split('.')[0]

def assemble(pack):
    pack.mkdir(parents=True)
    for n in ('preview_worker.py','preview_route.py'):shutil.copyfile(HERE/n,pack/n)
    candidates={}
    for d in DIRS:
        for p in sorted((ROOT/d).glob('*.py')):candidates.setdefault(p.stem,p)
    wanted=set();todo=list(imports((HERE/'preview_worker.py').read_text()))+list(imports((HERE/'preview_route.py').read_text()))
    # Runtime uses the actual desktop engine for the few shared app helpers.
    while todo:
        name=todo.pop()
        if name in wanted or name not in candidates:continue
        wanted.add(name);p=candidates[name];src=p.read_text(encoding='utf8')
        rel=p.relative_to(ROOT);dest=pack/rel;dest.parent.mkdir(parents=True,exist_ok=True)
        if name=='select_trial173':
            old="checkpoint=ROOT/'engine123/pand-model/Pandemonium-Q8_0.gguf'"
            assert src.count(old)==1
            src=src.replace(old,"checkpoint=Path(os.environ['TM_PREVIEW_MODEL_ROOT'])/'pand/Pandemonium-Q8_0.gguf'")
            src=src.replace('stderr=subprocess.PIPE,timeout=300)','stderr=subprocess.PIPE,timeout=300,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))')
        compile(src,str(rel),'exec');dest.write_text(src,encoding='utf8');todo.extend(imports(src))
    assert {'draft_queue211','draft_reads211','select_trial173','staggered214','pair_trial176','overlap124','quantize_ultra','draft_assets','u8_recode'}<=wanted
    # Calibration is frozen by deterministic selection before qualification;
    # no recording-name lookup or training in the desktop worker.
    cfg={}
    for field,name in [('speaker','speaker143-cv.json'),('sequence','sequence147-cv.json')]:
        cases=json.loads((ROOT/'engine123'/name).read_text());key=sorted(cases)[0];fold=cases[key]
        cfg[field]={k:fold[k] for k in ('mean','scale','coefficients')}
        assert len(cfg[field]['mean'])+1==len(cfg[field]['coefficients']) and all(x>0 for x in cfg[field]['scale'])
    (pack/'frozen-calibration.json').write_text(json.dumps(cfg,sort_keys=True),encoding='utf8')
    native=ROOT/'engine123/hybrid/target/release';joint=ROOT/'engine123/pand-build/bin/Release'
    for path,exe in [(native,'warm_native211.exe'),(joint,'pand_probe.exe')]:
        dest=pack/path.relative_to(ROOT);dest.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path/exe,dest/exe)
        for dll in path.glob('*.dll'):shutil.copyfile(dll,dest/dll.name)
    shutil.copyfile(ROOT/'cpucheck.exe',pack/'cpucheck.exe')
    # Runtime provisioned by the build, never pip-install executable code on
    # the user's machine. Package provenance and license metadata travel with it.
    subprocess.run([sys.executable,'-m','pip','install','--disable-pip-version-check','--no-compile','--only-binary=:all:','--target',str(pack/'runtime'),'onnx==1.20.0','onnxruntime==1.24.2','numpy==2.3.5','scipy==1.16.3','sherpa-onnx==2.0.4'],check=True)
    for p in pack.rglob('__pycache__'):
        if p.is_dir():shutil.rmtree(p)
    # Keep project and upstream notices, and dependency dist-info metadata.
    notices=pack/'notices';notices.mkdir()
    for path in (ROOT/'pand-upstream/LICENSE',ROOT/'pand-upstream/LICENSE.txt',ROOT/'pand-upstream/ggml/LICENSE',ROOT/'engine123/hybrid/Cargo.lock'):
        if path.is_file():shutil.copyfile(path,notices/(path.parent.name+'-'+path.name))
    metadata=json.loads(subprocess.check_output(['cargo','metadata','--format-version','1','--locked'],cwd=ROOT/'engine123/hybrid',text=True,encoding='utf8'))
    crates=[]
    for pkg in metadata['packages']:
        if not pkg.get('source'):continue
        row={k:pkg.get(k) for k in ('name','version','license','license_file','source','repository')};crates.append(row)
        src=Path(pkg['manifest_path']).parent;dest=notices/'rust'/f"{pkg['name']}-{pkg['version']}"
        for candidate in src.iterdir():
            if candidate.is_file() and candidate.name.upper().startswith(('LICENSE','COPYING','NOTICE')) and candidate.stat().st_size<2*1024**2:
                dest.mkdir(parents=True,exist_ok=True);shutil.copyfile(candidate,dest/candidate.name)
        if pkg.get('license_file') and (src/pkg['license_file']).is_file():
            dest.mkdir(parents=True,exist_ok=True);shutil.copyfile(src/pkg['license_file'],dest/Path(pkg['license_file']).name)
    (notices/'RUST-DEPENDENCIES.json').write_text(json.dumps(crates,indent=2),encoding='utf8')
    (notices/'MODEL-SOURCES.txt').write_text('Optional, direct user-local model downloads (not included):\nNVIDIA / altunenes parakeet-rs (pinned ONNX export and local quantization)\nMoondream / damgoe parakeet-ultra (CC BY 4.0)\nBUT-FIT Pandemonium / winds-ai GGUF (CC BY 4.0)\niamdgarcia ConvTasNet Libri2Mix sepnoisy ONNX (CC BY-SA; original unmodified asset)\n3D-Speaker CAM++ / csukuangfj ONNX mirror\nhttps://huggingface.co/altunenes/parakeet-rs\nhttps://huggingface.co/damgoe/parakeet-ultra-onnx-int8\nhttps://huggingface.co/winds-ai/Pandemonium-gguf\nhttps://huggingface.co/iamdgarcia/ConvTasNet_Libri2Mix_sepnoisy_16k-onnx\nhttps://huggingface.co/csukuangfj/speaker-embedding-models\n',encoding='utf8')
    print('PREVIEW_COMPONENT_SOURCE_MODULES',len(wanted),sorted(wanted),flush=True)

def archive(pack,out):
    out.mkdir(parents=True,exist_ok=True);rows=[]
    for p in sorted(pack.rglob('*')):
        if p.is_file():rows.append([p.relative_to(pack).as_posix(),p.stat().st_size,digest(p)])
    data=json.dumps(rows,separators=(',',':')).encode();(pack/'manifest.json').write_bytes(data)
    dest=out/'Threadmark-22.1-Overlap-Component.zip'
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for n,_,_ in rows:z.write(pack/n,n)
        z.writestr('manifest.json',data)
    spec=dict(version='22.1-preview',url='https://github.com/jlc12three-ship-it/Threadmark-Updates/releases/download/v12.1/'+dest.name,size=dest.stat().st_size,expandedSize=sum(r[1] for r in rows),sha256=digest(dest),manifestSha256=hashlib.sha256(data).hexdigest())
    (out/'preview_component.json').write_text(json.dumps(spec),encoding='utf8')
    print('PREVIEW_COMPONENT',json.dumps(spec),flush=True)
if __name__=='__main__':
    path=ROOT/'preview-component';assemble(path);archive(path,ROOT/'out')
