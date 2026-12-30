"""Compare the two application builds with fresh projects and automatic speakers."""
import subprocess, sys, os, json
from pathlib import Path
from fixtures import APP, models, test_set
from turbo113 import apply

def check():
    base = APP/'runtime/python.exe'
    command = [base,'-B','-X','utf8','-u',Path(__file__).with_name("queue112.py"),'turbo']
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as proc:
        row = None
        for line in proc.stdout:
            if line.startswith("BENCHMARK "):
                row=json.loads(line.split(' ',1)[1])
            if line.startswith(("BENCHMARK ","CHECK ")):
                print(line.rstrip(),flush=True)
        assert proc.wait()==0 and row
        assert row['backend']=='CPU INT8'
        return row

if __name__=='__main__':
    long = os.getenv('QA_LENGTH')=='long'
    if long:
        apply(APP)
    models()
    test_set('en_us',1200 if long else 210)
    if not long:
        a=check()
        assert a['version']=='11.2' and a['audio']==210.22
        apply(APP)
    b=check()
    assert b['version']=='11.3'
    if long:
        assert b['audio']==1204.5 and b['reference']==2684
        assert b['wer']<=10.2 and b['gaps']==0
        print("PASS 20 minute recording and queue timing",flush=True)
    else:
        comparable=['audio','reference','backend']
        assert all(a[key]==b[key] for key in comparable)
        print('STATS', json.dumps(dict(
            percentSaved=round(100*(1-b['seconds']/a['seconds']),2),
            wordMatch=a['wordDigest']==b['wordDigest'],
            alignmentMatch=a['alignmentDigest']==b['alignmentDigest'],
            werDelta=round(b['wer']-a['wer'],3))),flush=True)
        assert b['wer']<=a['wer']+.5 and b['gaps']<=a['gaps']
        assert b['seconds'] < a['seconds'] * 1.08
