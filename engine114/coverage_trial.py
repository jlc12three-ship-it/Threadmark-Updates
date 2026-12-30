from pathlib import Path
import os,sys,json
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'prior/speech'))
from fixtures import models,test_set
from measure import run
def compare(loc,lang,duration,skip,reverse):
    test_set(loc,duration,skip=skip)
    rows={}
    for variant in (['raw',''] if reverse else ['','raw']):
        os.environ['THREADMARK_COVERAGE_TRIAL']=variant
        doc,row=run(variant or '11.3 control',loc=loc,lang=lang,flags=('--detail','efficient'))
        rows[variant]=row
    a,b=rows[''],rows['raw']
    print('COVERAGE_COMPARISON',json.dumps(dict(locale=loc,baselineWER=a['wer'],candidateWER=b['wer'],
        baselineSpeed=a['speed'],candidateSpeed=b['speed'],saved=round(100*(1-b['seconds']/a['seconds']),2),
        baselineRetries=a['timings']['aligned_retries'],candidateRetries=b['timings']['aligned_retries'],
        paddedGaps=b['timings']['padded_gaps'],paddingSaved=b['timings']['padding_saved'])),flush=True)
if __name__=='__main__':
    models()
    for loc,lang,duration,skip,reverse in ([('en_us','en',180,43,False)] if os.getenv('QA_CASE')=='en' else [('it_it','it',95,31,True),('sk_sk','sk',95,32,False)]):
        compare(loc,lang,duration,skip,reverse)
