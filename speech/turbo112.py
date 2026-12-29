"""Reproducible overlay for the pinned Threadmark 11.1 installation."""
from pathlib import Path

RUNTIME = '''

def configure_turbo(model):
    """Allow a bounded scratch pool within this worker only, before CT2 loads."""
    if model not in ("turbo", "turbo-int8"):
        return
    if os.getenv("THREADMARK_CPU_MODE") == "quiet":
        return
    # Leave the allocator defaults alone on constrained machines and respect
    # explicit overrides. The worker exits after the current recording.
    if _available_bytes() >= 4 * 1024**3:
        os.environ.setdefault("CT2_CPU_ALLOCATOR_CACHE_MB", "384")


def decoder_type(base, model):
    """Keep one exact CPU encoder output for the immediate independent retry.

    The aligned pass uses [1, 128, 3000]. The regular decoder asks for
    [128, 3000] and adds the same leading dimension before running CT2.
    Only share the acoustic representation, never tokens or decoder state.
    """
    if (model not in ("turbo", "turbo-int8")
            or os.getenv("THREADMARK_DETAIL") != "efficient"
            or os.getenv("THREADMARK_CPU_MODE") == "quiet"
            or _available_bytes() < 2 * 1024**3):
        return base

    class TurboModel(base):
        _single_clip = None
        reused_encodes = 0

        def encode(self, features):
            if getattr(self.model, "device", None) != "cpu":
                return super().encode(features)
            # Pop before comparison so failure or mismatch cannot leave stale state.
            previous, self._single_clip = self._single_clip, None
            if previous is not None and features.shape == (128, 3000):
                try:
                    if previous[0] == features.dtype and previous[1] == features.tobytes():
                        self.reused_encodes += 1
                        return previous[2]
                except MemoryError:
                    pass
            del previous
            encoded = super().encode(features)
            if features.shape == (1, 128, 3000):
                try:
                    self._single_clip = (features.dtype, features.tobytes(), encoded)
                except MemoryError:
                    pass
            return encoded

    return TurboModel
'''


def apply(root):
    def replace(file,old,new,n=1):
        path=root/file
        before=path.read_bytes()
        text=before.decode('utf8').replace('\r\n','\n')
        if text.count(old)!=n:
            raise ValueError(f"Expected {n} matches in {file}, found {text.count(old)}")
        ending='\r\n' if b'\r\n' in before else '\n'
        path.write_text(text.replace(old,new),encoding='utf8',newline=ending)

    replace('release.py','VERSION = "11.1"','VERSION = "11.2"')
    replace('web/app.js','id=appVersion>11.1</span>', 'id=appVersion>11.2</span>')
    replace('web/index.html','>11.1</small>', '>11.2</small>')
    replace('desktop_check.py','Threadmark 11.1 ·','Threadmark 11.2 ·',2)
    replace('engine/inference.py','        yield finish','        yield finish\n'+RUNTIME)
    worker='engine/run.py'
    replace(worker,'from inference import early_turns, thread_budget\n','')
    replace(worker,'from model_cache import prepare',
            'from inference import early_turns, thread_budget, configure_turbo, decoder_type\n'
            'configure_turbo(os.getenv("THREADMARK_MODEL_ID"))\n\nfrom model_cache import prepare')
    replace(worker,'whisper(WhisperModel, paths[args.model]',
            'whisper(decoder_type(WhisperModel, args.model), paths[args.model]')
    replace(worker,'        del model, source',
            '        reused = getattr(model, "reused_encodes", 0)\n        del model, source')
    replace(worker,'"parallel": concurrent, "threads": THREADS,',
            '"parallel": concurrent, "threads": THREADS, "reusedEncodes": reused,')
    replace('engine/channels.py','        model, backend = whisper(WhisperModel,',
            '        from inference import decoder_type\n'
            '        model, backend = whisper(decoder_type(WhisperModel, args.model),')
    replace('web/studio.js', '      "Final checks " + durationLabel(e.timings.finalChecks),\n    ].join(" · ")',
            '      "Final checks " + durationLabel(e.timings.finalChecks),\n'
            '      e.timings.reusedEncodes ? "Audio reused for " + e.timings.reusedEncodes + (e.timings.reusedEncodes === 1 ? " recheck" : " rechecks") : "",\n'
            '    ].filter(Boolean).join(" · ")')
    for name in ('release.py','desktop_check.py','engine/inference.py',worker,'engine/channels.py'):
        compile((root/name).read_bytes(),name,'exec')


if __name__ == '__main__':
    apply(Path.cwd())
