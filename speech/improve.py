"""Apply the 11.1 speech changes to a verified 11.0.1 App directory."""
from pathlib import Path
import sys, shutil


def apply(app):
    def change(name,old,new):
        target=app/name
        source=target.read_text(encoding="utf8")
        if source.count(old)!=1:
            raise RuntimeError(f"Unexpected {name} baseline at {old[:32]}")
        target.write_text(source.replace(old,new),encoding="utf8",newline="\n")
    change("workspace.py", "def settings(model, speakers):",
           r'''def settings(model, speakers, language="en", detail="efficient"):
    from engine.speech_language import validate
    validate(language, model)
    if detail not in ("efficient", "thorough"):
        raise ValueError("Choose Efficient or Thorough transcription.")''')
    change("workspace.py", "        \"speakers\": speakers if speakers == \"stereo\" else int(speakers),",
           r'''        "speakers": speakers if speakers == "stereo" else int(speakers),
        "language": language,
        "detail": detail,''')
    change("workspace.py", r'''    flags = []
    speakers = str(item["speakers"])''',
           r'''    flags = ["--language", item.get("language", "en"), "--detail", item.get("detail", "thorough")]
    speakers = str(item["speakers"])''')
    change("workspace.py", "if speakers != \"1\" and item.get(\"_reviewMode\") == \"assist\":",
           "if speakers != \"1\" and item.get(\"_reviewMode\") == \"assist\" and item.get(\"language\",\"en\") == \"en\":")
    change("workspace.py", "settings(update.get(\"model\"), update.get(\"speakers\"))",
           r'''settings(update.get("model"), update.get("speakers"),
                                  update.get("language", "en"), update.get("detail", "efficient"))''')
    change("workspace.py", "values = settings(model, saved[\"speakers\"])",
           r'''language = saved.get("language", "en")
                if language != "en" and model.endswith(".en"):
                    # A rollback may have changed the preferred model.
                    model = "turbo"
                values = settings(model, saved["speakers"], language, saved.get("detail","efficient"))''')
    change("workspace.py", r'''            db.execute(
                "CREATE TABLE IF NOT EXISTS project_sources''',
           r'''            # Leave the six-column receipt untouched for older installations.
            db.execute("""CREATE TABLE IF NOT EXISTS recording_options (
                project TEXT PRIMARY KEY REFERENCES recording_imports(project) ON DELETE CASCADE,
                language TEXT NOT NULL, detail TEXT NOT NULL)""")
            db.execute("DELETE FROM recording_options WHERE project NOT IN (SELECT project FROM recording_imports)")
            db.execute(
                "CREATE TABLE IF NOT EXISTS project_sources''')
    change("workspace.py", "\"SELECT project,title,ext,expected,model,speakers FROM recording_imports ORDER BY rowid\"",
           r'''"""SELECT r.project,r.title,r.ext,r.expected,r.model,r.speakers,
                              COALESCE(o.language,'en'),COALESCE(o.detail,'thorough')
                       FROM recording_imports r LEFT JOIN recording_options o ON o.project=r.project
                       ORDER BY r.rowid"""''')
    change("workspace.py", "key, title, ext, expected, model, speakers = receipt",
           "key, title, ext, expected, model, speakers, language, detail = receipt")
    change("workspace.py", "params = settings(model, speakers)",
           "params = settings(model, speakers, language, detail)")
    change("workspace.py", r'''        params = settings(options["model"], options["speakers"])
        if type(size)''',
           r'''        params = settings(options["model"], options["speakers"],
                          options.get("language", "en"), options.get("detail", "efficient"))
        if type(size)''')
    change("workspace.py", "        receipt = (key, title[:200], ext, size, params[\"model\"], str(params[\"speakers\"]))",
           r'''        receipt = (key, title[:200], ext, size, params["model"], str(params["speakers"]),
                   params["language"], params["detail"])''')
    change("workspace.py", "db.execute(\"INSERT INTO recording_imports VALUES (?,?,?,?,?,?)\", receipt)",
           r'''db.execute("INSERT INTO recording_imports VALUES (?,?,?,?,?,?)", receipt[:6])
                db.execute("INSERT INTO recording_options VALUES (?,?,?)", (key, *receipt[6:]))''')
    change("workspace.py", "                db.execute(\"DELETE FROM recording_imports WHERE project=?\", (data[\"id\"],))",
           r'''                db.execute("DELETE FROM recording_options WHERE project=?", (data["id"],))
                db.execute("DELETE FROM recording_imports WHERE project=?", (data["id"],))''')
    change("workspace.py", "            db.execute(\"DELETE FROM recording_imports WHERE project=?\", (key,))",
           r'''            db.execute("DELETE FROM recording_options WHERE project=?", (key,))
            db.execute("DELETE FROM recording_imports WHERE project=?", (key,))''')
    change("workspace.py", "            params = settings(options[\"model\"], options[\"speakers\"])",
           r'''            params = settings(options["model"], options["speakers"],
                              options.get("language", data.get("language", "en")),
                              options.get("detail", data.get("detail", "thorough")))''')
    change("workspace.py", "            reply = options.get(\"reply\", False)",
           r'''            from engine.speech_language import validate
            language = validate(item.get("language","en"), model)
            reply = options.get("reply", False)''')
    change("workspace.py", r'''                model=model,
                channel=channel,''',
           r'''                model=model,
                language=language,
                channel=channel,''')
    change("engine/run.py", "    args = parser.parse_args()",
           r'''    parser.add_argument("--language", choices=("en", "it", "sk"), default="en")
    parser.add_argument("--detail", choices=("efficient", "thorough"), default="thorough")
    args = parser.parse_args()
    from speech_language import configure
    configure(args.language, args.model)
    os.environ["THREADMARK_DETAIL"] = args.detail
    if args.language != "en":
        args.assist = False''')
    change("engine/run.py", "        result = process(args)",
           r'''        result = process(args)
        result["evidence"].update(language=args.language, detail=args.detail)''')
    change("engine/run.py", "clear English speech.",
           "clear speech in the selected language.")
    change("engine/transcription_overlap.py", "class AudioBlocks:",
           r'''from speech_language import current, replies
REPLIES = replies(REPLIES)


class AudioBlocks:''')
    change("engine/transcription_overlap.py", "snippet, language=\"en\",",
           "snippet, language=current(), task=\"transcribe\",")
    change("engine/transcription_overlap.py", "    if (len(words) < 6 or audio is None",
           r'''    if current() != "en":
        # The collapsed-ending rule relies on English negatives.
        return words
    if (len(words) < 6 or audio is None''')
    change("engine/recheck.py", "    start, end = request[\"start\"], request[\"end\"]",
           r'''    from speech_language import configure
    configure(request.get("language","en"), request["model"])
    start, end = request["start"], request["end"]''')
    change("engine/recheck.py", "from transcription_overlap import SAMPLE_RATE, REPLIES",
           r'''from transcription_overlap import SAMPLE_RATE, REPLIES
    from speech_language import current''')
    change("engine/recheck.py", "padded, language=\"en\",",
           "padded, language=current(), task=\"transcribe\",")
    change("engine/recheck.py", "re.fullmatch(\"[a-zA-Z]+(?:-[a-zA-Z]+)?\", label)",
           "re.fullmatch(r\"[^\\W\\d_]+(?:-[^\\W\\d_]+)?\", label)")
    change("engine/overlap_review.py", "def reading(x, intervals, model):",
           r'''def reading(x, intervals, model):
    from speech_language import current''')
    change("engine/overlap_review.py", "        language=\"en\",",
           "        language=current(), task=\"transcribe\",")
    change("engine/checkpoints.py", "params = [SCHEMA, version, start, stop, side, inside, hotwords,",
           r'''params = [SCHEMA, version, start, stop, side, inside, hotwords,
                  os.getenv("THREADMARK_LANGUAGE", "en"), os.getenv("THREADMARK_DETAIL", "thorough"),''')
    change("engine/transcription_overlap.py", "    def section(self, a, b):",
           r'''    def read_only_view(self):
        """Independent page-backed view for the voice thread, no shared seek pointer."""
        return np.asarray(np.memmap(self._storage, dtype="<f4", mode="r",
                                    offset=self._offset*4, shape=(self._length,)))

    def section(self, a, b):''')
    change("engine/inference.py", r'''    """Only share an immutable short mapping. Long recordings use a seekable buffer."""
    import numpy as np
    return (model == "base.en" and backend == "CPU INT8"
            and os.getenv("THREADMARK_CPU_MODE", "balanced") == "balanced"
            and isinstance(audio, np.ndarray) and not audio.flags.writeable
            and 12 * 16000 <= len(audio) <= 196 * 16000
            and _logical_cpus() >= 6 and _available_bytes() >= 2 * 1024**3)
''',
           r'''    """Budget for two detector threads alongside recognition. Quiet stays serial."""
    import numpy as np
    if os.getenv("THREADMARK_CPU_MODE", "balanced") == "quiet":
        return False
    if not (12 * 16000 <= len(audio) and _logical_cpus() >= 4):
        return False
    if not (isinstance(audio, np.ndarray) and not audio.flags.writeable
            or callable(getattr(audio, "read_only_view", None))):
        return False
    # The recognition model is already resident when we check this.
    return _available_bytes() >= 2 * 1024**3
''')
    change("engine/inference.py", "    from concurrent.futures import ThreadPoolExecutor",
           r'''    if hasattr(audio, "read_only_view"):
        try:
            audio = audio.read_only_view()
        except (OSError, MemoryError, ValueError, OverflowError):
            # Keep serial detection on hosts where we cannot map the track.
            yield None
            return
    from concurrent.futures import ThreadPoolExecutor''')
    change("engine/inference.py", "            return future.result()",
           r'''            try:
                return future.result()
            except (OSError, MemoryError, RuntimeError, ValueError):
                # ASR has released the large model. Try again serially with
                # the original detector and a fresh voice-runtime session.
                if locate is not None:
                    return locate(audio, folder, progress)
                return detect_bounded(audio, folder / "segmentation.onnx",
                                      str(folder / "embedding.onnx"), progress)''')
    change("engine/transcription_overlap.py", "def read_words(audio, model, start, stop, inside, hotwords, beam):",
           r'''def efficient(model):
    return (os.getenv("THREADMARK_DETAIL") == "efficient"
            and os.getenv("THREADMARK_MODEL_ID") in ("turbo", "turbo-int8")
            and getattr(getattr(model, "model", None), "n_mels", 0) == 128)


def read_words(audio, model, start, stop, inside, hotwords, beam):''')
    change("engine/transcription_overlap.py", r'''    segments, _ = model.transcribe(
        snippet,''',
           r'''    if beam == 3 and efficient(model):
        beam = 1
    segments, _ = model.transcribe(
        snippet,''')
    change("engine/transcription_overlap.py", "    if len(stretched) >= 3 or any(w[\"end\"]-w[\"start\"] >= 3.0 for w in stretched):",
           r'''    # The large encoder pads even a one-second retry to a full context.
    # In Efficient mode spend that time only where alignment is unreliable.
    retry = len(stretched) >= 3 or any(w["end"]-w["start"] >= 3.0 for w in stretched)
    if retry and efficient(model):
        retry = any(w["probability"] < .5 or w["end"]-w["start"] >= 4 for w in stretched)
    if retry:''')
    change("engine/transcription_overlap.py", r'''        if weak:
            _isolated_alternative''',
           r'''        if weak and not efficient(model):
            _isolated_alternative''')
    change("engine/run.py", "    progress(2, \"Detecting speech\")",
           r'''    begun = time.monotonic()
    progress(2, "Detecting speech")''')
    change("engine/run.py", "    progress(21, f\"Transcribing speech · {backend}\")",
           r'''    ready = time.monotonic()
    progress(21, f"Transcribing speech · {backend}")''')
    change("engine/run.py", "        del model, source",
           r'''        decoded = time.monotonic()
        concurrent = finish is not None
        del model, source''')
    change("engine/run.py", r'''    turns = []
    evidence_activity = activity''',
           r'''    joined = time.monotonic()
    turns = []
    evidence_activity = activity''')
    change("engine/run.py", r'''    if assisted is not None:
        result''',
           r'''    result["evidence"]["timings"] = {
        "preparation": round(ready-begun, 3), "recognition": round(decoded-ready, 3),
        "voiceWait": round(joined-decoded, 3), "finalChecks": round(time.monotonic()-joined, 3),
        "parallel": concurrent, "threads": THREADS,
    }
    if assisted is not None:
        result''')
    change("engine/run.py", "    THREADS = thread_budget(args.model)",
           r'''    os.environ["THREADMARK_MODEL_ID"] = args.model
    THREADS = thread_budget(args.model)''')
    change("release.py", "VERSION = \"11.0.1\"",
           "VERSION = \"11.1\"")
    change("web/index.html", ">11.0.1</small>",
           ">11.1</small>")
    change("web/app.js", "id=appVersion>11.0.1</span>",
           "id=appVersion>11.1</span>")
    shutil.copyfile(Path(__file__).parent/'additions/engine/speech_language.py',app/'engine/speech_language.py')
    for file in [*app.glob("*.py"),*app.glob("engine/*.py")]:
        compile(file.read_bytes(),file.name,"exec")


if __name__=="__main__":
    apply(Path.cwd())
