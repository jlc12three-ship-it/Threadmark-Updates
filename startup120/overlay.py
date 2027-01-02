"""Apply a fully pinned textual overlay to the approved 12.0 payload."""
from pathlib import Path
import json,hashlib
def sha(b):return hashlib.sha256(b).hexdigest()
def apply(app):
 app=Path(app).resolve()
 for name,row in json.loads(Path(__file__).with_name('changes.json').read_text(encoding='utf8')).items():
  path=app/name
  assert app in path.resolve().parents and not path.is_symlink(),name
  a=path.read_bytes() if path.exists() else b''
  assert (sha(a) if path.exists() else None)==row['before'],name
  lines=a.decode('utf8').splitlines(keepends=True)
  for start,end,value in reversed(row['edits']):lines[start:end]=value
  b=''.join(lines).encode('utf8');assert sha(b)==row['after'],name
  path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b)
if __name__=='__main__':
 import sys
 apply(sys.argv[1])
