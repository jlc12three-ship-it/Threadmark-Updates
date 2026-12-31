"""English-only optional Deep listening refinement, after the released safety gate."""
from residual_lab import refine

def guarded(request,audio,raw,estimates,spans,hints,tracks,voice_hints):
    """The original two-voice gate must pass first. Independent gates again
    on refined audio; retain every original identifying hint and playback
    when the revised estimates cannot be independently supported.
    """
    if request.get("language")!="en" or request.get("enhancement")!="deep-separate":
        return estimates,spans,hints
    try:
        import numpy as np
        out=refine(audio,raw)
        if np.array_equal(out,raw):return estimates,spans,hints
        alternate,activity=tracks(audio,out)
        new_hints=voice_hints(request,alternate,activity)
        if any(a is not None and a!=b for a,b in zip(hints,new_hints)):
            return estimates,spans,hints
        # No new identity claim derives from transformed audio.
        return alternate,activity,hints
    except (ImportError,OSError,RuntimeError,ValueError,MemoryError,ArithmeticError):
        return estimates,spans,hints
