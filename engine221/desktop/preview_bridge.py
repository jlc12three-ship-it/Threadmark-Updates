"""Desktop entry point for the opt-in English overlapping speech preview.

Never changes the default model or sends audio over the network. A preview
worker has its own lifetime, scratch space and model cache. A failed optional
pass is discarded completely before the original Rapid route resumes.
"""
from pathlib import Path
import json, math, os, subprocess, sys, tempfile

MODEL = 'overlap-221'
PACK = Path(__file__).resolve().parent / 'overlap221'
RELEASE = '22.1-preview'
RATE = 16000
MAX_SECONDS = 180  # initial validated size bound; no chunk speaker-ID stitching


def eligible(args, seconds):
    return (args.language == 'en' and args.speakers == 0 and
            args.detail == 'efficient' and not any(getattr(args, n, False)
            for n in ('assist', 'hybrid', 'reduce_noise')) and 15 <= seconds <= MAX_SECONDS)


def activity(turns, duration):
    # Sweep exact local intervals, counting distinct speakers (not turns).
    events = {}
    for t in turns:
        a,b,s = float(t['start']),float(t['end']),t['speaker']
        if type(s) is not int or not 0 <= s < 16 or not 0 <= a < b <= duration+.02:
            raise ValueError('Invalid speaker interval')
        a,b=min(a,duration),min(b,duration)
        if b<=a:continue
        events.setdefault(a,[]).append((s,1));events.setdefault(b,[]).append((s,-1))
    from collections import Counter
    count=Counter();speech=[];overlap=[];prev=0.
    def add(dst,a,b):
        if b<=a:return
        if dst and dst[-1][1]==a:dst[-1][1]=b
        else:dst.append([a,b])
    for at,changes in sorted(events.items()):
        n=sum(v>0 for v in count.values())
        if n:add(speech,prev,at)
        if n>1:add(overlap,prev,at)
        for s,d in changes:count[s]+=d
        prev=at
    return speech,overlap


def render(payload, duration, collect):
    if type(payload) is not dict or payload.get('engine') != RELEASE:
        raise ValueError('Unexpected preview output')
    source=payload['words'];turns=payload['turns']
    if not isinstance(source,list) or not source or len(source)>max(200,int(duration*35)):
        raise ValueError('Unexpected preview word count')
    if not isinstance(turns,list) or len(turns)>max(200,int(duration*35)):
        raise ValueError('Unexpected speaker interval count')
    speech,overlaps=activity(turns,duration)
    words=[];speakers=[]
    for item in sorted(source,key=lambda w:(w['start'],w['end'])):
        start,end=float(item['start']),float(item['end']);who=item.get('speaker');text=item['text']
        if not (math.isfinite(start) and math.isfinite(end) and 0<=start<=end<=duration+.02):
            raise ValueError('Invalid preview word clock')
        if who is not None and (type(who) is not int or not 0<=who<16):raise ValueError('Invalid speaker identity')
        if not isinstance(text,str) or not text.strip() or len(text)>250 or any(ord(c)<32 for c in text):
            raise ValueError('Invalid preview word text')
        start,end=min(start,duration),min(end,duration)
        if end<=start:continue
        shared=any(a<end and b>start for a,b in overlaps)
        # The research scores are not calibrated token probabilities. Do
        # not invent a high confidence score for uncalibrated output.
        words.append(dict(start=start,end=end,text=' '+text.strip(),probability=0.,
                          overlap=shared,check_voice=shared or who is None,
                          check_text=shared,inferred_voice=shared))
        speakers.append(who)
    if not words:raise ValueError('No valid spoken words')
    segments=collect(words,speakers,[],duration)
    if not segments:raise ValueError('No preview transcript')
    return dict(duration=round(duration,3),segments=segments,evidence=dict(
        backend=RELEASE,speech=speech,overlaps=overlaps,
        experimentalEngine=dict(version='22.1',mode='staggered',confidenceCalibrated=False,
                                warmAcrossRecordings=False)),
        notes='Experimental English overlap engine. Speaker labels and wording during simultaneous speech need review. Confidence scores are not yet calibrated.')


def try_preview(args,audio,progress,collect,device_notice,pack=None):
    """Return (validated result or None, safe reason); no partial result merges."""
    duration=len(audio)/RATE
    if not eligible(args,duration):return None,'recording or settings outside preview scope'
    try:
        if pack is None:
            from preview_component import provision
            pack=provision(args.models,progress)
        worker=pack/'preview_worker.py'
        if not worker.is_file():return None,'preview component unavailable'
        device_notice('cpu')
        progress(2,'Preparing experimental English engine')
        # User audio is passed as bounded 16kHz PCM, never as a URL. Outputs
        # are disposable and are not published until fully validated.
        with tempfile.TemporaryDirectory(prefix='threadmark-overlap-') as temporary:
            temp=Path(temporary);pcm=temp/'source.pcm';out=temp/'result.json'
            audio.astype('<f4').tofile(pcm)
            env=dict(os.environ,PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',ORT_DISABLE_TELEMETRY='1')
            env.pop('PYTHONPATH',None)
            env['TM_DESKTOP_ENGINE']=str(Path(__file__).resolve().parent)
            # Job is bound by the parent worker before any child can start.
            from preview_job import bind
            job=bind()
            with subprocess.Popen([sys.executable,'-B','-u',str(worker),str(args.models.resolve()),str(pcm),str(out)],
                                  cwd=temp,env=env,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,
                                  text=True,encoding='utf-8',errors='replace',creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)) as child:
                for line in child.stdout:
                    try:
                        notice=json.loads(line)
                        if notice.get('previewStage') in ('assets','quantize','recognise','overlap'):
                            progress(max(2,min(98,float(notice['progress']))),str(notice['stage'])[:140])
                    except (ValueError,KeyError,TypeError,AttributeError):continue
                if child.wait()!=0:return None,'preview processing unavailable'
            if not out.is_file() or out.stat().st_size>32*1024**2:return None,'invalid preview output'
            result=render(json.loads(out.read_bytes()),duration,collect)
            # Retain job handle until worker exit; cancellation kills native descendants.
            assert job is not None
            return result,None
    except Exception:
        return None,'preview could not finish safely'
