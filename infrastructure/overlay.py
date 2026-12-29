"""Overlay only desktop lifecycle hooks on the validated 10.4 tree."""
from pathlib import Path
import shutil,json,sys,os
from recover import ROOT
def apply(app):
    def change(file,old,new):
        path=app/file
        text=path.read_text(encoding="utf8")
        if text.count(old)!=1: raise ValueError(f"Unknown baseline {file}: {old[:35]}")
        path.write_text(text.replace(old,new),encoding="utf8",newline="\n")
    for f in ('gate.py','publisher.json'):
        shutil.copyfile(ROOT/('infrastructure' if f.endswith('.py') else '')/f,app/f)
    change("release.py",'VERSION = "10.4"','VERSION = "11.0.1"')
    change("desktop_check.py","10.3 desktop check","11 desktop check")
    change("server.py","        name=updates.prepare()",'''        from gate import before
        name=before(updates)''')
    change("server.py","                open_window(url)",'''                open_window(url)
                from gate import launch_ready
                launch_ready()''')
    change("server.py","    webbrowser.open(url)",'''    if not webbrowser.open(url):
        raise RuntimeError("Set a default browser and retry.")''')
    change("server.py",'    main()','''    try:
        main()
    except Exception as exc:
        from gate import LOG, log_setup
        log_setup(DATA)
        LOG.error("Startup stopped %s",type(exc).__name__)
        raise
''')
    change("desktop_updates.py","            if not best or version(name)",'''            from gate import valid_archive
            if not valid_archive(path,current,name):
                # Leave unrelated inbox files intact. Ignore unverifiable packages.
                continue
            if not best or version(name)''')
    change("desktop_updates.py","                online = self.publisher.is_file()","                online = True")
    change("desktop_updates.py",'                    config = json.loads(self.publisher.read_text("utf8"))','''                    from gate import FEED as config''')
    change("desktop_updates.py",'                config = json.loads(self.publisher.read_text("utf8"))','                from gate import FEED as config')
    change("desktop_updates.py","        self.check(startup=True)","        self.check(startup=False)")
    change("update_feed.py",'        temp.rename(destination)', '''        receipt=destination.with_suffix(".receipt")
        with tempfile.NamedTemporaryFile(dir=inbox, suffix=".part", delete=False) as record:
            record.write(notice)
            record.flush()
            os.fsync(record.fileno())
        try:
            os.replace(record.name,receipt)
            temp.rename(destination)
        finally:
            Path(record.name).unlink(missing_ok=True)''')
    change("update_feed.py",'        raise Invalid("Release already present. Check the Updates folder.")','''        from gate import valid_archive
        if valid_archive(destination,base,info["version"]):
            return name
        if destination.is_symlink() or not destination.is_file():
            raise Invalid("Check the update folder.")
        import secrets
        destination.rename(destination.with_suffix(".invalid-"+secrets.token_hex(6)))''')
    change("update_feed.py","timeout=12,","timeout=5 if limit==16384 else 20,")
    change("restart_desktop.py","    subprocess.Popen(**opts)\n    return True",'''    launcher=origin.parent/"Threadmark.exe"
    if reopen and os.name=="nt" and (origin.parent/"inventory.json").is_file() and launcher.is_file():
        opts.update(args=[str(launcher)],cwd=origin.parent)
    subprocess.Popen(**opts)
    return True''')
    # Leave every application action, speech engine, model and library schema intact.
    for obsolete in ('Start Threadmark.cmd','Threadmark-*-Stage-Report.md','Threadmark-Roadmap.md','START-HERE.txt'):
        for p in app.glob(obsolete): p.unlink()
    for p in (app/"launcher").glob("*"):
        if p.suffix.lower() in (".go",".syso",".mod") or p.name=="BUILD.txt": p.unlink()
    (app/"START-HERE.txt").write_text("Threadmark 11 for Windows\n\nUse the Threadmark desktop or Start menu shortcut. Check the launcher for updates, repair, logs and previous version recovery. Your library remains in its original location. Optional models download when selected.\\n".replace("\\n","\n"),encoding="utf8")
    change("web/app.js","id=appVersion>10.4</span> · Private preview","id=appVersion>11.0.1</span> · Windows")
    change("web/index.html",">10.4</small>",">11.0.1</small>")
    change("web/updates.js","Automatically check for updates","Automatically check and install on launch")
    change("web/updates.js","Threadmark checks at launch and in the background. Online downloads need your approval. ","The new Threadmark launcher applies verified updates before opening your library. ")
    change("web/updates.js","Putting a trusted update ZIP in this folder also authorises it for the next launch.","Updates found while you work can wait until your next launch.")
    change("web/updates.js","// Notice-only startup check. Downloading a network update requires the user's","// In-session checks leave ongoing work alone. An immediate restart requires a")
