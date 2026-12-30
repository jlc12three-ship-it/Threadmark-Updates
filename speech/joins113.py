"""Bound the cost of repeated decoding at overlapping 30-second boundaries."""

JOIN = '''

def _same_boundary(words, following, end, stop):
    """Require two consecutive matching anchors and coverage through the cut."""
    if len(words) < 2 or len(following) < 2:
        return False
    left = words[-2:]
    names = [normalized(w) for w in left]
    if not all(names) or any(w["probability"] < .5 or w["end"] <= w["start"]
                             or w.get("check_text") for w in left):
        return False
    hits = []
    for i, word in enumerate(following[:-1]):
        if word["start"] > end+.4:
            break
        pair = following[i:i+2]
        if (names == [normalized(w) for w in pair]
                and all(abs(midpoint(a)-midpoint(b)) <= .36 for a,b in zip(left,pair))
                and all(w["probability"] >= .55 and not w.get("check_text") for w in pair)):
            hits.append(i+1)
    if len(hits) != 1:
        return False
    # A gap, uncertain word or stretched token warrants the original decoder.
    covered = following[hits[0]]["end"]
    for word in following[hits[0]+1:]:
        if covered >= stop-.10:
            break
        if (word["start"]-covered > .48 or word["end"]-word["start"] > 1.3
                or word["probability"] < .5 or word.get("check_text")):
            return False
        covered = max(covered, word["end"])
    return covered >= stop-.10


def _confirmed_retry(segments, model, start, stop, preview):
    """Suspend the native iterator while the next complete window is read.

    A five-second overlap gives the next window full context on both sides
    of this cut. The next window never recursively requests another preview.
    """
    tail = []
    segments = iter(segments)
    for segment in segments:
        yield segment
        if not segment.words:
            continue
        tail.extend(dict(text=w.word,start=start+w.start,end=start+w.end,
                         probability=w.probability) for w in segment.words[-2:])
        tail = tail[-2:]
        last = segment.words[-1].end
        if not (.005 < stop-start-last <= 2.2 and len(tail) == 2
                and abs(last-model.aligned_end) < .005
                and stop-OVERLAP <= tail[0]["start"]):
            continue
        # Keep the original generator alive so a disagreement can resume
        # the exact same pass, including short replies and final syllables.
        if _same_boundary(tail, preview(), start+last, stop):
            model.confirmed_joins += 1
            return
        yield from segments
        return
'''

WINDOWS = '''    plan = iter(window_plan(start, end, speech))
    current = next(plan, None)
    buffered = None
    while current is not None:
        start, stop, inside = current
        following = next(plan, None)
        words, cuts = [], []
        if buffered is not None:
            words, cuts = buffered
            buffered = None
        elif inside is None or inside:
            if (following is not None and following[2] and inside
                    and stop-start == WINDOW and stop-following[0] >= OVERLAP-.001
                    and isinstance(getattr(model, "confirmed_joins", None), int)
                    and getattr(getattr(model, "model", None), "device", None) == "cpu"
                    and isinstance(audio,(np.ndarray,AudioBlocks)) and side == "mix"):
                def preview():
                    nonlocal buffered
                    if buffered is None:
                        buffered = decode_chunk(audio, model, *following, hotwords, side)
                    return buffered[0]
                words,cuts = decode_chunk(audio,model,start,stop,inside,hotwords,side,
                                          preview=preview, next_window=following)
            else:
                words, cuts = decode_chunk(audio, model, start, stop, inside, hotwords, side)
        current = following
'''

# A complete 11.2 window was already verified with the original unrestricted
# decoder. A preview-dependent window must also bind its neighbouring inputs.
CACHE = '''        chunk = memoryview(audio[round(start * 16000):round(stop * 16000)])
        block = chunk if chunk.c_contiguous else chunk.tobytes()
        def fingerprint(identity):
            digest = hashlib.sha256(json.dumps(identity, allow_nan=False).encode())
            digest.update(block)
            return digest
        digest = fingerprint(params)
        keys = [digest.digest()]
        if code.name == "transcription_overlap.py" and decode.__name__ == "decode_chunk":
            legacy = "0708355ed033abe52d4f828d07096c9d70d4386dcb349b2179142c8e6e6003b0"
            keys.append(fingerprint([params[0], legacy, *params[2:]]).digest())
        if next_window is not None:
            a,b,spans=next_window
            digest.update(json.dumps([a,b,spans],allow_nan=False).encode())
            adjacent = memoryview(audio[round(a*16000):round(b*16000)])
            digest.update(adjacent if adjacent.c_contiguous else adjacent.tobytes())
            del adjacent
            keys.append(digest.digest())
        del block,chunk
        for key in keys:
            path = Path(directory) / (key.hex() + ".window")
            try:
                return _read(path, key)
            except (OSError, ValueError, TypeError, RecursionError):
                pass
        key = digest.digest()
        path = Path(directory) / (key.hex() + ".window")
        output = decode(audio, model, start, stop, inside, hotwords, side, **options)
'''


def apply(root,fix):
    inf="engine/inference.py"
    fix(inf,"        reused_encodes = 0", """        reused_encodes = 0
        confirmed_joins = 0
        aligned_end = -1.

        def add_word_timestamps(self, *args, **kwargs):
            final = super().add_word_timestamps(*args, **kwargs)
            self.aligned_end = final if final is not None else -1.
            return final""")
    worker="engine/run.py"
    fix(worker,'        del model, source','        confirmed = getattr(model, "confirmed_joins", 0)\n        del model, source')
    fix(worker,'"reusedEncodes": reused,','"reusedEncodes": reused, "confirmedJoins": confirmed,')
    module="engine/transcription_overlap.py"
    fix(module,"def read_words(audio, model, start, stop, inside, hotwords, beam):",
        JOIN+"\n\ndef read_words(audio, model, start, stop, inside, hotwords, beam, *, preview=None):")
    fix(module,"            segments, _ = model.transcribe(snippet, beam_size=3, **options)",
        """            segments, _ = model.transcribe(snippet, beam_size=3, **options)
            if preview is not None:
                segments = _confirmed_retry(segments, model, start, stop, preview)""")
    fix(module,'def decode_chunk(audio, model, start, stop, inside, hotwords, side="mix"):\n    words = read_words(audio, model, start, stop, inside, hotwords, 3)',
        '''def decode_chunk(audio, model, start, stop, inside, hotwords, side="mix", *, preview=None):
    options = {"preview":preview} if preview is not None else {}
    words = read_words(audio, model, start, stop, inside, hotwords, 3, **options)''')
    def between(file,first,last,replacement):
        text=(root/file).read_text(encoding='utf8')
        i=text.index(first)
        fix(file,text[i:text.index(last,i)],replacement)
    between(module,"    for start, stop, inside in window_plan(start, end, speech):",
            "        committed, pending, review = (",WINDOWS)
    cache="engine/checkpoints.py"
    fix(cache,'    def read(audio, model, start, stop, inside, hotwords, side="mix"):',
        '    def read(audio, model, start, stop, inside, hotwords, side="mix", *, next_window=None, **options):')
    fix(cache,'            return decode(audio, model, start, stop, inside, hotwords, side)',
        '            return decode(audio, model, start, stop, inside, hotwords, side, **options)')
    between(cache,'        digest = hashlib.sha256(json.dumps(params,','        try:\n            _save(path, key, output)',CACHE)
    fix("web/studio.js",'      e.timings.reusedEncodes ?', '''      e.timings.confirmedJoins ? "Overlaps confirmed " + e.timings.confirmedJoins : "",
      e.timings.reusedEncodes ?''')
    for file in [module,cache]:
        compile((root/file).read_bytes(),file,'exec')
