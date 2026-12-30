"""Same-machine CPU candidate screen on fresh projects with fixed public references."""
import os,sys,json
from pathlib import Path
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'prior/speech'))
from fixtures import models,test_set
from measure import run

# The unmodified decoder path is retained in the candidate code while new
# policies are opt-in. Each run gets separate fresh checkpoints.
def compare(locale,lang,seconds,skip,variants):
    test_set(locale,seconds,skip=skip)
    runs=[]
    for variant in variants:
        os.environ['THREADMARK_TURBO_VARIANT']=variant
        doc,row=run(variant or '11.3 policy control',loc=locale,lang=lang,
                    flags=('--detail','efficient'))
        assert doc['evidence']['language']==lang
        row['variant']=variant
        row['possibleGaps']=sum('Possible gap' in s.get('flags',()) for s in doc['segments'])
        runs.append(row)
    base=next(r for r in runs if not r['variant'])
    for row in runs:
        if not row['variant']:continue
        summary=dict(locale=locale,policy=row['variant'],saved=round(100*(1-row['seconds']/base['seconds']),2),
                     werDelta=round(row['wer']-base['wer'],2),
                     gapDelta=row['possibleGaps']-base['possibleGaps'],
                     baselineWER=base['wer'],wer=row['wer'],baselineSpeed=base['speed'],speed=row['speed'],
                     encoderFrames=row['timings'].get('encoderFrames'),encoderCalls=row['timings'].get('encoderCalls'),
                     greedyAccepted=row['timings'].get('greedyAccepted'),greedyRejected=row['timings'].get('greedyRejected'))
        print('COMPARISON',json.dumps(summary),flush=True)
    return runs

if __name__=='__main__':
    models()
    # Rotate the control's position to reduce the first-run warm-cache bias.
    mode=os.getenv('QA_CASE','en')
    if mode=='en':
        rows=compare('en_us','en',210,12,['compact','', 'greedy','seams','compact+greedy+seams'])
    else:
        rows=compare('sk_sk','sk',90,19,['','compact+greedy+seams'])
        rows+=compare('it_it','it',90,19,['compact+greedy+seams',''])
    # Screening reports *all* variants, including candidate regressions;
    # subsequent paired qualification chooses only a passing policy.
    assert all(row['seconds']>0 and row['reference']>30 for row in rows)
    print('PASS trial completed',flush=True)
