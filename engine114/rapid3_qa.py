"""Integrated language-aware window policy gates, independent from shipping."""
import os
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from rapid_qa import ready,compare,queue
ready()
case=os.getenv('QA_CASE','long')
if case=='long':queue()
elif case=='en':
    for seconds,skip in [(180,12),(130,43)]:
        compare('en_us','en',seconds,skip,n=1)
elif case=='pt':
    for seconds,skip in [(80,30),(95,50)]:
        compare('pt_br','pt',seconds,skip,n=1)
else:
    for seconds,skip in [(100,29),(100,43)]:
        compare('sk_sk','sk',seconds,skip,n=1)
