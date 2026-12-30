"""Represent only changed lines from the pinned released app."""
from pathlib import Path
from difflib import SequenceMatcher
import json,hashlib
base=Path('released/App')
target=Path('candidate/App')
rows={}
for path in sorted(target.rglob('*')):
    if not path.is_file() or '__pycache__' in path.parts or path.suffix not in {'.py','.js','.json','.css','.html','.md','.txt','.cmd'}:
        continue
    relative=str(path.relative_to(target))
    old=base/relative
    b=old.read_bytes() if old.exists() else b''
    c=path.read_bytes()
    if c==b:continue
    # Only include changed lines. Keep exact source bytes and line endings.
    a,k=b.decode().splitlines(keepends=True),c.decode().splitlines(keepends=True)
    edits=[(i,j,''.join(k[l:r])) for tag,i,j,l,r in SequenceMatcher(None,a,k,autojunk=False).get_opcodes() if tag!='equal']
    rows[relative]={'before':hashlib.sha256(b).hexdigest() if old.exists() else None,
                    'after':hashlib.sha256(c).hexdigest(),'edits':edits}
Path('engine114/changes.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False),encoding='utf8')
print('Changed files',list(rows))
