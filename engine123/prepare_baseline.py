from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/p) for p in ("engine114","prior/speech")]+[str(Path.cwd()/"engine"),str(Path.cwd())]
from rapid_qa import ready
ready()
