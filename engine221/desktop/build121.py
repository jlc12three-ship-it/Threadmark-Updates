"""Verified 12.0 -> 12.1 desktop candidate, with a small core delta."""
from pathlib import Path
import sys,shutil,os
# Reuse the already qualified setup, recovery and exact delta machinery.
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'engine120'))
# Generate the narrowly adapted prior build in the CI checkout; no updater
# or publisher keys/configuration modified.
source=(ROOT/'engine120/build120.py').read_text(encoding='utf8')
source=source.replace('ROOT = Path(__file__).resolve().parent.parent',f'ROOT = Path({str(ROOT)!r})')
source=source.replace('from overlay import apply','from apply_preview import apply')
source=source.replace('BASE = "11.9"','BASE = "12.0"').replace('TARGET = "12.0"','TARGET = "12.1"')
source=source.replace('4b7edeb6ef01088fd47e4573781b690a25ab9fc772617a8e99173b13dd533c3d','e2f4a15b53ef1929242617d48c4c94e64358ca9e2506dccfe46b4ec693730263')
source=source.replace('Update-from-11.8.zip','Update-from-11.9.zip').replace('manifest["base"] == "11.8"','manifest["base"] == "11.9"')
source=source.replace('{"engine/local_gap.py","engine/bounded_gap.py"}','{"engine/preview_bridge.py","engine/preview_job.py","engine/preview_component.py","engine/preview_component.json"}')
source=source.replace('apply(APP,ROOT/"engine120/release-changes.json")','apply(APP)\n    shutil.copyfile(OUT/"preview_component.json", APP/"engine/preview_component.json")')
source=source.replace('11.9 client','12.0 client').replace('11.9 Windows installer','12.0 Windows installer').replace('11.9 channel','12.0 channel')
assert 'Update-from-11.9.zip' in source and 'TARGET = "12.1"' in source and 'apply(APP)' in source
exec(compile(source,'build121-adapted','exec'),dict(__name__='__main__',__file__=__file__))
