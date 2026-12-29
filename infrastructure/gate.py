"""Threadmark desktop bootstrap. Enter only under the server's workspace session lock."""
import hashlib,json,os,sys,time,threading,logging,shutil,tempfile,zipfile
from pathlib import Path
from contextlib import suppress
from release import VERSION
from update_package import version, Invalid, digest, plain
from update_feed import checked_index, verify_ed25519, remote
from logging.handlers import RotatingFileHandler
ROOT=Path(__file__).resolve().parent
FEED=json.loads((ROOT/'publisher.json').read_text('utf8'))
KEY=bytes.fromhex(FEED['publicKey'])
LOG=logging.getLogger("ThreadmarkBootstrap")

def log_setup(data):
    if LOG.handlers: return
    try:
        logs=data/"Logs"
        logs.mkdir(mode=0o700,parents=True,exist_ok=True)
        handler=RotatingFileHandler(logs/"desktop.log",maxBytes=524288,backupCount=3,encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        LOG.addHandler(handler)
        LOG.setLevel(logging.INFO)
        LOG.propagate=False
    except OSError: LOG.addHandler(logging.NullHandler())

def emit(status,detail="",pct=-1,installed="",target=""):
    LOG.info("%s %s %s",status,installed,target)
    if os.getenv('ODDWORKS_UI')=='1' and os.getenv("THREADMARK_MANAGED_ROOT") is None:
        print('|'.join(('OW',installed,target,status,detail,str(pct))),flush=True)

def valid_archive(path,base,target,installed=False):
    """Pin both notice and bytes again before use. Offline installs can outlive a notice."""
    try:
        receipt=path.with_suffix(".receipt")
        if not plain(receipt) or not 64<receipt.stat().st_size<=16384 or not plain(path):
            return False
        raw=receipt.read_bytes()
        if installed:
            if not verify_ed25519(KEY,raw[64:],raw[:64]): return False
            doc=json.loads(raw[64:])
            from update_package import PRODUCT
            if doc['product']!=PRODUCT or doc['base']!=base: return False
        else:
            doc=checked_index(raw,KEY,base)
        return bool(doc and doc['version']==target and doc['size']==path.stat().st_size and digest(path)==doc['sha256'])
    except (ImportError,AttributeError,KeyError,OSError,ValueError,TypeError,RuntimeError):
        return False

def receipt_for(manager, name):
    from update_package import FILENAME
    for path in manager.inbox.glob("Threadmark-*.zip"):
        m=FILENAME.fullmatch(path.name)
        if m and m[1]==name and valid_archive(path,m[2],name,True):
            return path
    return None

def matches(manager,name,full=False):
    from update_package import relative
    if name==VERSION: return True
    try:
        package=receipt_for(manager,name)
        if not package: return False
        folder=manager.folder(name)
        with zipfile.ZipFile(package) as z:
            doc=json.loads(z.read("manifest.json"))
        if doc["version"]!=name: return False
        for file,size,sha,_ in doc["files"]:
            if not full and (file.startswith(("runtime/site/","runtime/overlap/","models/","analysis_models/"))):
                continue
            p=folder/relative(file)
            if p.resolve()!=p or not plain(p) or p.stat().st_size!=size or digest(p)!=sha:
                return False
        return True
    except (OSError,ValueError,KeyError,TypeError,zipfile.BadZipFile): return False

def before(manager):
    from desktop_updates import atomic
    log_setup(manager.data)
    current=manager.state["current"]
    if not manager.usable:
        emit("Recovery mode","Using the installed copy. Check update storage in Settings.",0,VERSION,VERSION)
        return VERSION
    mode=os.environ.get("ODDWORKS_ACTION","auto")
    try:
        atomic(manager.publisher,FEED)
        if mode=="restore" and manager.state["previous"]:
            manager.write(rollback=True)
        if manager.state["rollback"] or manager.state["trial"]:
            selected=manager.prepare()
            if not matches(manager,selected,True):
                manager.write(current=VERSION,previous="",trial="",install="",rollback=False)
                selected=VERSION
            emit("Restored previous version","Your project library has been kept.",90,selected,selected)
            return selected
        if not matches(manager,current,mode=="repair"):
            manager.restore(True)
            current=manager.state["current"]
            if not matches(manager,current,True):
                manager.write(current=VERSION,previous="",trial="",install="",rollback=False)
                current=VERSION
            emit("Recovered installation","A damaged release has been set aside.",90,current,current)
            return current
        if mode=="restore":
            emit("No earlier version","This is the original installed release.",100,current,current)
            return current
        if mode=="repair":
            from desktop_updates import probe
            probe(manager.folder(current),current)
            emit("Installation checked","The local server passed its startup check.",100,current,current)
            return current
        if manager.state["auto"] or mode=="check" or manager.state["install"]:
            emit("Checking for updates","Contacting the signed Threadmark release channel.",-1,current,current)
            ready=manager.local(current)
            if not ready:
                notice=remote(FEED,current,manager.inbox,manager.cancel,check_only=True)
                if notice and notice["version"]!=manager.state["blocked"]:
                    target=notice["version"]
                    last=[-1]
                    def progress(done,total):
                        pct=int(100*done/total)
                        if pct>last[0]:
                            emit("Downloading update","Only changed files are downloaded.",pct,current,target)
                            last[0]=pct
                    remote(FEED,current,manager.inbox,manager.cancel,expected=notice,progress=progress)
                    ready=manager.local(current)
                    if not ready: raise Invalid("Could not verify update.")
            if ready:
                emit("Verifying update","Checking files and testing startup in a temporary library.",-1,current,ready[0])
                manager.write(install=ready[0])
                result=manager.prepare()
                if result==current:
                    manager.write(blocked=ready[0],install="",notice="This update failed validation. Your installation was kept.")
                    emit("Update set aside","The last working version will open.",95,current,current)
                else: emit("Update verified","Starting the updated application.",100,result,result)
                return result
            manager.write(onlineCheck=int(time.time()),lastCheck=int(time.time()))
            emit("Up to date","The installed version is current.",100,current,current)
    except Exception as err:
        LOG.warning("Startup check deferred %s",type(err).__name__)
        emit("Continuing offline","The update could not be verified. Opening the last working version.",0,current,current)
    return current if current==VERSION or matches(manager,current) else VERSION

def launch_ready():
    emit("Ready","Opening your local library.",100)

def select_launcher():
    from workspace import DATA
    from desktop_updates import Updates
    manager=Updates(DATA,ROOT)
    name=manager.state['current']
    if manager.usable and name!=VERSION and not (manager.state['trial'] or manager.state['rollback']) and matches(manager,name):
        changed=manager.folder(name)/'Threadmark.exe'
        if digest(changed)!=digest(ROOT/'Threadmark.exe'):
            print(name,flush=True)
if __name__=='__main__':
    select_launcher()
