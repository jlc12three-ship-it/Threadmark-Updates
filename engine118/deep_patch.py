"""Derive the exact production candidate from released source; English review only."""
from pathlib import Path

def candidate(path):
    s=path.read_text(encoding='utf8')
    # Retain the legacy threshold on all existing callers.
    a='def joint_frames(estimates, spans, within=None):'
    assert s.count(a)==1
    s=s.replace(a,'def joint_frames(estimates, spans, within=None, *, relative=.01):')
    a='power.mean(axis=1, keepdims=True) * 0.01'
    assert s.count(a)==1
    s=s.replace(a,'power.mean(axis=1, keepdims=True) * relative')
    a='        a, b = queries\n        if a is not None and b is not None and a @ b >= 0.65:'
    assert s.count(a)==1
    s=s.replace(a,'''        a, b = queries
        # A long Deep selection cannot establish two speakers from a faint
        # residual alone. Keep the existing short-reply/Standard paths.
        if (request.get("language")=="en" and request.get("enhancement")=="deep-separate"
                and estimates.shape[1]>=6.4*RATE and (a is None or b is None)
                and joint_frames(estimates,spans,relative=.05)<20):
            raise ReviewError(WEAK)
        if a is not None and b is not None and a @ b >= 0.65:''')
    code=(Path(__file__).with_name('residual_lab.py')).read_text()
    code=code[code.index('def refine('):code.index('def scores(')]
    code=code.replace('def refine(audio, signals):','def _spectral_refine(audio, signals):').replace('    x=np.asarray','    import numpy as np\n    from scipy.signal import stft, istft\n    x=np.asarray',1).replace('confidence*.65','confidence*.40')
    guard=(Path(__file__).with_name('deep_guard.py')).read_text()
    guard=guard[guard.index('def guarded('):].replace('def guarded(request,audio,raw,estimates,spans,hints,tracks,voice_hints):','def _guarded_refine(request,audio,raw,estimates,spans,hints):').replace('out=refine(audio,raw)','out=_spectral_refine(audio,raw)').replace('request.get("enhancement")!="deep-separate":','request.get("enhancement")!="deep-separate" or len(audio)<6.4*RATE:')
    a='def compare(request, audio, load_model):'
    assert s.count(a)==1
    s=s.replace(a,code+'\n'+guard+'\n\n'+a)
    a='    hints = voice_hints(request, estimates, spans)'
    assert s.count(a)==1
    s=s.replace(a,a+'\n    estimates, spans, hints = _guarded_refine(request, audio, raw, estimates, spans, hints)')
    return s
