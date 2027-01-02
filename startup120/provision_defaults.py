"""Build-time model provisioning: separate from versioned application payload.
Never send recordings or credentials. Exact upstream weights and derived compact
weights are verified against the released manifest before packaging.
"""
import sys,tempfile
from pathlib import Path
app=Path(sys.argv[1]).resolve();sys.path[:0]=[str(app),str(app/'engine')]
from model_cache import MANIFEST,installed,install
from rapid_install import SPEC,install as install_rapid
from compact_ct2 import convert
base=app/'default_models';base.mkdir(exist_ok=True)
report=lambda n:None
if not installed(base,'rapid'):
 install_rapid(base/'rapid',SPEC,report)
assert installed(base,'rapid')==base/'rapid'
with tempfile.TemporaryDirectory(dir=base.parent,prefix='.build-model-') as t:
 source=Path(t)/'turbo';source.mkdir()
 for name,spec in MANIFEST['turbo'].items():install(source/name,spec,report)
 if not installed(base,'turbo-int8'):
  convert(source,base/'turbo-int8','turbo',app/'engine/models.json',expected=MANIFEST['turbo-int8'])
assert installed(base,'turbo-int8')==base/'turbo-int8'
print('PASS all standard speech models provisioned and cryptographically verified')
