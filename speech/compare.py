from measure import run
for lang in ['en','it','sk']:
    loc='en_us' if lang=='en' else lang+'_'+lang
    doc,s=run('Fixed windows',loc=loc,lang=lang,flags=('--detail','efficient'))
    assert doc['evidence']['language']==lang and s['wer']<45
