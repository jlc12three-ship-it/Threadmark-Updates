import os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT))
from rapid_qa import ready,compare
ready()
lang=os.getenv('QA_CASE','sk')
locale={'sk':'sk_sk','pt':'pt_br'}[lang]
for seconds,skip in [(180,48),(120,74)]:
    compare(locale,lang,seconds,skip,n=1)
