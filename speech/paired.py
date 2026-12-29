"""Match both versions to the same machine, speech and original Turbo model."""
import subprocess,sys,json
from measure import run,APP
a,x=run('11.0.1')
subprocess.run([sys.executable,'-B','-X','utf8','../../speech/improve.py'],check=True)
b,y=run('11.1',flags=('--detail','efficient'))
print('STATS same-runner',round(x['seconds']/y['seconds'],3),'word-error difference',round(y['wer']-x['wer'],3))
assert y['wer']<x['wer']+2 and y['words']>=.97*x['words']
for lang in ('it','sk'):
    doc,s=run('11.1',loc=lang+'_'+lang,lang=lang,flags=('--detail','efficient'))
    assert doc['evidence']['language']==lang and s['wer']<=18 and s['words']>=.9*s['reference']
