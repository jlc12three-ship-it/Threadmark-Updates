"""Apply the Threadmark 11.3 engine update to the verified 11.2 installer."""
from pathlib import Path
import download113

EARLY = '''

def detect_and_check(audio, args, detect):
    """Read the verified Turbo weights alongside speech detection.

    Only check existing files. A silent or unusable source must never
    trigger a new model download. Keep detection on its original thread.
    """
    if (args.model not in ("turbo", "turbo-int8") or _logical_cpus() < 4
            or os.getenv("THREADMARK_CPU_MODE") == "quiet"
            or len(audio) < 30 * 16000 or _available_bytes() < 2 * 1024**3):
        return detect(audio), None
    from concurrent.futures import ThreadPoolExecutor
    from model_cache import installed
    try:
        pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="verify")
    except (RuntimeError, MemoryError):
        return detect(audio), None
    with pool:
        try:
            checked = pool.submit(installed, args.models, args.model)
        except (OSError, RuntimeError, MemoryError):
            return detect(audio), None
        activity = detect(audio)
        try:
            folder = checked.result()
        except (OSError, RuntimeError, MemoryError):
            folder = None
        return activity, folder
'''


def apply(root):
    root=Path(root)
    def fix(file,old,new,n=1):
        path=root/file
        original=path.read_bytes()
        text=original.decode('utf8').replace('\r\n','\n')
        if text.count(old)!=n:
            raise ValueError(f"Unexpected {file} baseline: {text.count(old)} matches, expected {n}")
        path.write_text(text.replace(old,new),encoding='utf8',
                        newline='\r\n' if b'\r\n' in original else '\n')
    download113.apply(root)
    fix('release.py','VERSION = "11.2"','VERSION = "11.3"')
    fix('web/app.js','id=appVersion>11.2</span>', 'id=appVersion>11.3</span>')
    fix('web/index.html','>11.2</small>', '>11.3</small>')
    fix('desktop_check.py','Threadmark 11.2 ·','Threadmark 11.3 ·',2)
    fix('engine/inference.py','    return TurboModel','    return TurboModel\n'+EARLY)
    fix('engine/model_cache.py','def prepare(root, model, speakers, progress):',
        'def prepare(root, model, speakers, progress, *, checked_model=None):')
    fix('engine/model_cache.py','        usable = installed(root, group)',
        '        usable = checked_model if group == model and checked_model is not None else installed(root, group)')
    worker='engine/run.py'
    fix(worker,'    activity = activity_for(audio)',
        '    from inference import detect_and_check\n'
        '    activity, verified = detect_and_check(audio, args, activity_for)')
    fix(worker,'    paths = prepare(args.models, args.model, args.speakers, progress)',
        '    paths = prepare(args.models, args.model, args.speakers, progress, checked_model=verified)')
    fix(worker,'"parallel": concurrent, "threads": THREADS,',
        '"parallel": concurrent, "parallelCheck": verified is not None, "threads": THREADS,')
    import joins113
    joins113.apply(root,fix)
    for name in ('release.py','desktop_check.py','engine/inference.py','engine/model_cache.py',worker):
        compile((root/name).read_bytes(),name,'exec')


if __name__ == '__main__':
    apply(Path.cwd())
