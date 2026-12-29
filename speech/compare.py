"""Run real CPU jobs with separate temporary workspaces for every pass."""
from measure import run
for lang in ['it','sk']:
    doc,s=run('Efficient',loc=lang+'_'+lang,lang=lang,flags=('--detail','efficient'))
    assert doc['evidence']['language']==lang and s['wer']<45, "Check the language or recognition result"
a,x=run('Efficient', flags=('--detail','efficient'))
b,y=run('Thorough', flags=('--detail','thorough'))
print('Time ratio',x['seconds']/y['seconds'],'WER difference',x['wer']-y['wer'])
