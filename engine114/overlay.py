"""Install narrow source changes into the SHA-verified released tree."""
import hashlib
import json
from pathlib import Path
APP=Path.cwd()
ROOT=Path(__file__).parent
def apply(app=APP,manifest=ROOT/"changes.json"):
    for relative, row in json.loads(Path(manifest).read_text(encoding='utf8')).items():
        destination=app/relative
        assert destination.resolve().is_relative_to(app.resolve())
        if row['before'] is None:
            assert not destination.exists(),relative
            data=b''
        else:
            data=destination.read_bytes()
            assert hashlib.sha256(data).hexdigest()==row['before'],relative
        lines=data.decode().splitlines(keepends=True)
        for start,stop,replacement in reversed(row['edits']):
            lines[start:stop]=[replacement]
        result=''.join(lines).encode()
        assert hashlib.sha256(result).hexdigest()==row['after'],relative
        destination.parent.mkdir(parents=True,exist_ok=True)
        destination.write_bytes(result)
    print("PASS overlay matches released source",flush=True)
if __name__=='__main__':apply()
