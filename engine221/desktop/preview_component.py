"""Signed-update-rooted, on-demand optional native preview component."""
from pathlib import Path, PurePosixPath
import hashlib,json,os,re,shutil,stat,tempfile,zipfile
SPEC=Path(__file__).with_name('preview_component.json')
MAX_BYTES=1024**3
MAX_FILES=16000

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def read_spec(path=SPEC):
    v=json.loads(path.read_bytes())
    assert v['version']=='22.1-preview' and v['url']=='https://github.com/jlc12three-ship-it/Threadmark-Updates/releases/download/v12.1/Threadmark-22.1-Overlap-Component.zip'
    assert 0<v['size']<=MAX_BYTES and 0<v['expandedSize']<=2*MAX_BYTES
    assert all(re.fullmatch('[0-9a-f]{64}',v[k]) for k in ('sha256','manifestSha256'))
    return v

def safe(name):
    p=PurePosixPath(name)
    return (not p.is_absolute() and p.as_posix()==name and all(re.fullmatch(r'[a-zA-Z0-9_.+@ -]+',x) and x not in ('.','..') and not x.endswith((' ','.')) for x in p.parts)
            and not any(x.split('.')[0].upper() in ('CON','PRN','AUX','NUL',*(f'COM{i}' for i in range(1,10)),*(f'LPT{i}' for i in range(1,10))) for x in p.parts))

def manifest(data,spec):
    if hashlib.sha256(data).hexdigest()!=spec['manifestSha256']:raise ValueError('Component manifest mismatch')
    rows=json.loads(data);keys=set();total=0
    if type(rows) is not list or not 0<len(rows)<=MAX_FILES:raise ValueError('Invalid component inventory')
    for name,size,digest in rows:
        if not safe(name) or name.casefold() in keys or name=='manifest.json' or type(size) is not int or not 0<=size<=MAX_BYTES or not re.fullmatch('[0-9a-f]{64}',digest):raise ValueError('Invalid component member')
        keys.add(name.casefold());total+=size
    if total!=spec['expandedSize']:raise ValueError('Component size mismatch')
    if 'preview_worker.py' not in keys:raise ValueError('Missing component worker')
    return rows

def verified(folder,spec):
    try:
        if folder.is_symlink() or not folder.is_dir():return False
        rows=manifest((folder/'manifest.json').read_bytes(),spec)
        files={p.relative_to(folder).as_posix() for p in folder.rglob('*') if p.is_file()}
        if files!={r[0] for r in rows}|{'manifest.json'}:return False
        return all((folder/n).resolve().is_relative_to(folder.resolve()) and not (folder/n).is_symlink() and (folder/n).stat().st_size==s and sha(folder/n)==h for n,s,h in rows)
    except (OSError,ValueError,TypeError,KeyError):return False

def extract(archive,folder,spec):
    if archive.stat().st_size!=spec['size'] or sha(archive)!=spec['sha256']:raise ValueError('Component archive mismatch')
    with zipfile.ZipFile(archive) as z:
        items=z.infolist();names={i.filename for i in items}
        if len(items)!=len(names) or len(items)>MAX_FILES+1:raise ValueError('Unexpected ZIP inventory')
        info=z.getinfo('manifest.json')
        if info.file_size>4*1024**2:raise ValueError('Component manifest too large')
        data=z.read(info);rows=manifest(data,spec)
        if names!={r[0] for r in rows}|{'manifest.json'}:raise ValueError('Unexpected component file')
        folder.mkdir()
        for name,size,d in rows:
            i=z.getinfo(name)
            if i.file_size!=size or stat.S_ISLNK(i.external_attr>>16) or i.is_dir():raise ValueError('Invalid ZIP member')
            p=folder/name;p.parent.mkdir(parents=True,exist_ok=True)
            with z.open(i) as r,p.open('xb') as f:shutil.copyfileobj(r,f,1024**2)
            if p.stat().st_size!=size or sha(p)!=d:raise ValueError('Component file mismatch')
        (folder/'manifest.json').write_bytes(data)
    if not verified(folder,spec):raise ValueError('Component validation failed')

def provision(models,progress):
    spec=read_spec();cache=Path(models)/'overlap-221-component';cache.mkdir(parents=True,exist_ok=True)
    target=cache/spec['sha256']
    if verified(target,spec):return target
    if shutil.disk_usage(cache).free<spec['size']+spec['expandedSize']+64*1024**2:raise ValueError('Not enough storage for preview component')
    from model_cache import fetch
    with tempfile.TemporaryDirectory(dir=cache,prefix='.fetch-') as d:
        tmp=Path(d);archive=tmp/'component.zip';stage=tmp/'verified'
        fetch(archive,spec,lambda n:progress(2+min(5,5*n/spec['size']),f'Downloading verified overlap component · {n/1e6:.0f} of {spec["size"]/1e6:.0f} MB'))
        extract(archive,stage,spec)
        if target.exists():
            if verified(target,spec):return target
            import uuid
            held=cache/('held-'+uuid.uuid4().hex);target.rename(held)
        else:held=None
        try:stage.rename(target)
        except OSError:
            if held and not target.exists():held.rename(target)
            raise
        if held:shutil.rmtree(held,ignore_errors=True)
    return target
