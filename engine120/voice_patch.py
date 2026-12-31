from pathlib import Path
from patch import swap

def memo(app):
    root=app/"engine";p=root/"voice_runtime.py"
    code=Path(__file__).with_name("voice_memo.txt").read_text()
    swap(p,'_current = ContextVar("voice_session", default=None)','_current = ContextVar("voice_session", default=None)\n'+code)
    swap(p,'    token = _current.set(pool)\n    try:',"""    token = _current.set(pool)
    memo_token=_memo.set(None)
    try:""")
    swap(p,'        pool.clear()\n        _current.reset(token)','''        pool.clear()
        state=_memo.get()
        if state is not None:state["cache"].clear()
        _memo.reset(memo_token)
        _current.reset(token)''')
    swap(p,'        pool.clear()  # Even unusual callers can keep at most one live model.','''        pool.clear()  # Even unusual callers can keep at most one live model.
        state=_memo.get()
        if state is not None:state["cache"].clear()''')
    p=root/"refine_short_turns.py"
    swap(p,'def embedding(extractor, samples):\n    stream = extractor.create_stream()', '''def embedding(extractor,samples):
    return voice_runtime.memoized(extractor,samples,_embedding) if voice_runtime.memo_enabled() else _embedding(extractor,samples)

def _embedding(extractor, samples):
    stream = extractor.create_stream()''')
    p=root/"recluster_speakers.py"
    swap(p,'        stream = extractor.create_stream()\n        stream.accept_waveform(SAMPLE_RATE, samples)\n        stream.input_finished()\n        if extractor.is_ready(stream):\n            vector = np.asarray(extractor.compute(stream), dtype=np.float32)\n            norm = np.linalg.norm(vector)\n            if norm > 0:\n                vectors.append(vector / norm)\n                indices.append(index)', '''        if voice_runtime.memo_enabled():
            from refine_short_turns import embedding
            vector=embedding(extractor,samples)
            if vector is not None:
                vectors.append(vector)
                indices.append(index)
        else:
            stream = extractor.create_stream()
            stream.accept_waveform(SAMPLE_RATE, samples)
            stream.input_finished()
            if extractor.is_ready(stream):
                vector = np.asarray(extractor.compute(stream), dtype=np.float32)
                norm = np.linalg.norm(vector)
                if norm > 0:
                    vectors.append(vector / norm)
                    indices.append(index)''')
    p=root/"run.py"
    swap(p,'    begun = time.monotonic()\n    progress(2, "Detecting speech")','''    begun = time.monotonic()
    if args.model=="rapid" and args.language=="en" and args.speakers!=1:
        voice_runtime.enable_memo()
    progress(2, "Detecting speech")''')
    swap(p,'**rapid_stats, **voice_reads,','**rapid_stats, **voice_reads, **voice_runtime.memo_stats(),')

def prefetch(app):
    root=app/"engine";p=root/"inference.py"
    swap(p,'def early_turns(audio, folder, model, backend, progress, *, locate=None):','def early_turns(audio, folder, model, backend, progress, *, locate=None, prefetch=None):')
    swap(p,'''        if locate is not None:
            future = pool.submit(locate, audio, folder, update)
        else:
            future = pool.submit(detect_bounded, audio, folder / "segmentation.onnx",
                                 str(folder / "embedding.onnx"), update)''','''        if prefetch is not None:
            def work():
                turns=detect_bounded(audio,folder/"segmentation.onnx",str(folder/"embedding.onnx"),update)
                try:
                    return turns,prefetch(audio,turns,folder)
                except (OSError,MemoryError,RuntimeError,ValueError):
                    return turns,None
            future=pool.submit(work)
        elif locate is not None:
            future = pool.submit(locate, audio, folder, update)
        else:
            future = pool.submit(detect_bounded, audio, folder / "segmentation.onnx",
                                 str(folder / "embedding.onnx"), update)''')
    swap(p,'''                return detect_bounded(audio, folder / "segmentation.onnx",
                                      str(folder / "embedding.onnx"), progress)''','''                turns=detect_bounded(audio,folder/"segmentation.onnx",str(folder/"embedding.onnx"),progress)
                return (turns,None) if prefetch is not None else turns''')
    p=root/"run.py"
    swap(p,'def identify(audio, models, count, profiles=None, cuts=None, words=None, activity=None, detected=None, *, hybrid=None):','def identify(audio, models, count, profiles=None, cuts=None, words=None, activity=None, detected=None, *, hybrid=None, cached_vectors=None):')
    swap(p,'    indices, vectors = extract_embeddings(audio, turns, voice, counter(86, 94, "Matching voices"))','''    if cached_vectors is not None and not cuts:
        indices,vectors=cached_vectors
    else:
        indices, vectors = extract_embeddings(audio, turns, voice, counter(86, 94, "Matching voices"))''')
    swap(p,'    locate = {"locate": hybrid.locate} if hybrid else {}\n    with early_turns','''    locate = {"locate": hybrid.locate} if hybrid else {}
    use_prefetch=(args.model=="rapid" and args.language=="en" and args.speakers!=1 and hybrid is None
                  and os.getenv("THREADMARK_CPU_MODE","balanced")=="balanced")
    cached_vectors=None
    if use_prefetch:
        def fetch_vectors(track,turns,folder):
            from recluster_speakers import extract_embeddings
            with voice_runtime.session():
                return extract_embeddings(track,turns,str(folder/"embedding.onnx"))
        locate["prefetch"]=fetch_vectors
    with early_turns''')
    swap(p,'            detected = finish()\n        elif hybrid is not None:', '''            value=finish()
            if use_prefetch:detected,cached_vectors=value
            else:detected=value
        elif hybrid is not None:''')
    swap(p,'                         detected, **extra)','                         detected, cached_vectors=cached_vectors, **extra)')
    swap(p,'**rapid_stats, **voice_reads,','**rapid_stats, **voice_reads, **({"prefetchedVoice":int(cached_vectors is not None)} if use_prefetch else {}),')
