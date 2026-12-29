from measure import run, APP
import sys
sys.path.insert(0,str(APP/'engine'))
from model_cache import prepare
prepare(APP/'models','small',1,lambda *a:None)
for lang in ['en','it','sk']:
    loc='en_us' if lang=='en' else lang+'_'+lang
    doc,s=run('Small Efficient',loc=loc,lang=lang,model='small',flags=('--detail','efficient'))
    assert doc['evidence']['language']==lang and s['wer']<45
