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
    change("web/app.js", "const modelNames = {",
           r'''const speechLanguages = { en: "English", it: "Italian · Italiano", sk: "Slovak · Slovenčina" };
const modelNames = {''')
    change("web/app.js", "    '<label>English speech model<select name=\"model\" aria-describedby=\"model-advice\">' +",
           r'''    '<label>Spoken language<select name="language" aria-describedby="language-hint">' +
    Object.entries(speechLanguages).map(([id, name]) =>
      '<option value="' + id + '"' + (id === (defaults.language || "en") ? " selected" : "") + ">" + name + "</option>"
    ).join("") + '</select></label>' +
    '<div class="speaker-help tiny" id="language-hint" role="status" hidden></div>' +
    '<label>Speech model<select name="model" aria-describedby="model-advice">' +''')
    change("web/app.js", "    '<label>Speakers<select name=\"speakers\">' +",
           r'''    '<div id="turbo-detail" hidden><label>Turbo decoding<select name="detail" aria-describedby="detail-hint">' +
    '<option value="efficient">Efficient</option><option value="thorough"' +
    (defaults.detail === "thorough" ? " selected" : "") + '>Thorough</option></select></label>' +
    '<div class="speaker-help tiny" id="detail-hint">Efficient limits repeat passes. Thorough checks more alternatives. Both retain word timings and speaker labels.</div></div>' +
    '<label>Speakers<select name="speakers">' +''')
    change("web/app.js", r'''    const explain = () => {
      const compact''',
           r'''    const language = $("#form select[name=language]");
    const hint = $("#language-hint");
    const detail = $("#turbo-detail");
    let englishModel = recogniser.value;
    const explain = () => {
      const english = language.value === "en";
      if (english) englishModel = recogniser.value;
      hint.hidden = english;
      if (!english) {
        const download = recogniser.value === "turbo" && !models.includes("turbo");
        hint.textContent = (download ? "Turbo downloads 1.62 GB on first use. " : "") +
          "Transcribes in " + speechLanguages[language.value].split(" · ")[0] +
          ". Automatic overlap suggestions and English analysis tools are designed for English speech.";
      }
      detail.hidden = !["turbo", "turbo-int8"].includes(recogniser.value);
      const compact''')
    change("web/app.js", r'''    recogniser.addEventListener("change", explain);
    explain();''',
           r'''    const selectLanguage = () => {
      const english = language.value === "en";
      const previous = recogniser.value;
      for (const option of recogniser.options) {
        option.disabled = !english && option.value.endsWith(".en");
      }
      if (!english && previous.endsWith(".en")) {
        recogniser.value = ["turbo", "turbo-int8", "large-v3", "large-v3-int8"]
          .find(id => models.includes(id)) || "turbo";
      } else if (english) {
        recogniser.value = englishModel;
      }
      explain();
    };
    language.addEventListener("change", selectLanguage);
    recogniser.addEventListener("change", explain);
    selectLanguage();''')
    change("web/app.js", "<span>Base works offline. Small and Turbo download on first use.</span>",
           "<span>Audio stays on this device. Only missing models download.</span>")
    change("web/app.js", "Cross-check unclear speakers with CAM++ and ResNet. Check up to eight short overlaps per mixed recording using Base English.",
           "English recordings only. Cross-check unclear speakers with CAM++ and ResNet and review up to eight short overlaps using Base English.")
    change("web/studio.js", "              model: settings.model,",
           r'''              model: settings.model,
              language: settings.language,
              detail: settings.detail,''')
    change("web/studio.js", "  if (kind === \"json\") return { segments, notes, title, duration, reports, speakerColors };",
           r'''  if (kind === "json") return { segments, notes, title, duration, reports, speakerColors,
    ...(project.language ? { language: project.language } : {}) };''')
    change("web/studio.js", "  const ids = Object.keys(modelNames).filter(id => models.includes(id));",
           r'''  const english = !project?.language || project.language === "en";
  const ids = Object.keys(modelNames).filter(id => models.includes(id) && (english || !id.endsWith(".en")));''')
    change("web/studio.js", r'''        modelNames[p.model],
        e.backend,''',
           r'''        speechLanguages[p.language || e.language],
        modelNames[p.model],
        ["turbo", "turbo-int8"].includes(p.model) && e.detail ?
          (e.detail === "efficient" ? "Efficient" : "Thorough") : "",
        e.backend,''')
    change("web/studio.js", "    audioProcessingDetails(e) +",
           r'''    (e.timings ? "<p>" + esc([
      "Recognition " + durationLabel(e.timings.recognition),
      e.timings.parallel ? "Speaker detection ran in parallel" : "Sequential processing",
      "Final checks " + durationLabel(e.timings.finalChecks),
    ].join(" · ")) + "</p>" : "") +
    audioProcessingDetails(e) +''')
    change("web/studio.js", "  const clean = mode === \"Clean\"",
           "  const clean = mode === \"Clean\" && (!project?.language || project.language === \"en\")")
    change("web/matching.js", "    installedReaders(\"base.en\") +",
           "    installedReaders(item.language && item.language !== \"en\" ? item.model : \"base.en\") +")
    change("formats.py", "        \"title\": \" \".join(title.splitlines()),",
           r'''        "title": " ".join(title.splitlines()),
        **({"language": raw["language"]} if raw.get("language") in ("en","it","sk") else {}),''')
    change("engine/transcription_overlap.py", r'''    if beam == 3 and efficient(model):
        beam = 1
    segments, _ = model.transcribe(
        snippet, language=current(), task="transcribe", beam_size=beam, word_timestamps=True,
        hotwords=hotwords or None, condition_on_previous_text=False, temperature=0.0)''',
           r'''    options = dict(language=current(), task="transcribe", word_timestamps=True,
                   hotwords=hotwords or None, condition_on_previous_text=False, temperature=0.0)
    if beam == 3 and efficient(model):
        # Each input is an existing, overlapping, at-most-30s window. Use the
        # fixed clip API so that a trailing pause does not trigger a second
        # padded encoder pass. Token alignment still supplies timed words.
        from faster_whisper import BatchedInferencePipeline
        pipeline = BatchedInferencePipeline(model)
        seconds = len(snippet) / SAMPLE_RATE
        segments, _ = pipeline.transcribe(
            snippet, clip_timestamps=[{"start":0, "end":seconds}], vad_filter=False,
            beam_size=1, batch_size=1, without_timestamps=True, **options)
        segments = list(segments)
        # Do not pass through silence guesses, repeated loops or a failed
        # alignment. Revert this one clip to the original decoder.
        if not segments or any(
                not seg.words or seg.compression_ratio > 2.4 or seg.avg_logprob < -1
                or seg.no_speech_prob > .6 or seg.words[-1].end > seconds+.2
                for seg in segments):
            segments, _ = model.transcribe(snippet, beam_size=3, **options)
    else:
        segments, _ = model.transcribe(snippet, beam_size=beam, **options)''')
    change("engine/transcription_overlap.py", r'''    if retry and efficient(model):
        retry = any(w["probability"] < .5 or w["end"]-w["start"] >= 4 for w in stretched)''',
           r'''    if retry and efficient(model):
        retry = any(w["probability"] < .35 and w["end"]-w["start"] >= 2 for w in stretched)
        if not retry:
            for word in stretched:
                if word["probability"] < .5:
                    word["check_text"] = True''')
    change("engine/transcription_overlap.py", "    weak = [i for i,w in enumerate(words) if w[\"probability\"] < .35]",
           r'''    weak = [i for i,w in enumerate(words) if w["probability"] < .35]
    if efficient(model):
        # Review suggestions are available via the full-context section
        # recheck. Keep each low-confidence word marked on the transcript.
        return words,cuts''')
    change("engine/transcription_overlap.py", "        if weak and not efficient(model):",
           "        if weak:")
    change("web/app.js", "\". Automatic overlap suggestions and English analysis tools are designed for English speech.\"",
           "\". Automatic overlap suggestions are off. Analysis tools are designed for English.\"")
    change("engine/models.json", "  \"base.en\": {",
           r'''  "small": {
    "config.json": {
      "url": "https://huggingface.co/Systran/faster-whisper-small/resolve/536b0662742c02347bc0e980a01041f333bce120/config.json",
      "sha256": "b55496ac7940a7ae47d2c01eab40edfd8701feec1229d9cce3b40014383fb828",
      "size": 2370
    },
    "model.bin": {
      "url": "https://huggingface.co/Systran/faster-whisper-small/resolve/536b0662742c02347bc0e980a01041f333bce120/model.bin",
      "sha256": "3e305921506d8872816023e4c273e75d2419fb89b24da97b4fe7bce14170d671",
      "size": 483546902
    },
    "tokenizer.json": {
      "url": "https://huggingface.co/Systran/faster-whisper-small/resolve/536b0662742c02347bc0e980a01041f333bce120/tokenizer.json",
      "sha256": "fb7b63191e9bb045082c79fd742a3106a12c99513ab30df4a0d47fa6cb6fd0ab",
      "size": 2203239
    },
    "vocabulary.txt": {
      "url": "https://huggingface.co/Systran/faster-whisper-small/resolve/536b0662742c02347bc0e980a01041f333bce120/vocabulary.txt",
      "sha256": "34ce3fe1c5041027b3f8d42912270993f986dbc4bb34cf27f951e34a1e453913",
      "size": 459861
    }
  },
  "base.en": {''')
    change("engine/recheck.py", "\"base.en\", \"small.en\", \"turbo\", \"large-v3\"",
           "\"base.en\", \"small.en\", \"small\", \"turbo\", \"large-v3\"")
    change("engine/run.py", "\"base.en\", \"small.en\", \"turbo\", \"large-v3\"",
           "\"base.en\", \"small.en\", \"small\", \"turbo\", \"large-v3\"")
    change("workspace.py", "\"base.en\", \"small.en\", \"turbo\", \"large-v3\"",
           "\"base.en\", \"small.en\", \"small\", \"turbo\", \"large-v3\"")
    change("workspace.py", "                if values[\"model\"] in COMPACT_MODELS:",
           r'''                if values["model"] == "small":
                    # Preserve a valid older preference on rollback.
                    stored["model"] = "turbo"
                    stored["smallMultilingual"] = True
                if values["model"] in COMPACT_MODELS:''')
    change("workspace.py", "                compact = saved.get(\"compactModel\")",
           r'''                if model == "turbo" and saved.get("smallMultilingual") is True:
                    model = "small"
                compact = saved.get("compactModel")''')
    change("workspace.py", "model = options.get(\"model\", item.get(\"model\") or \"base.en\")",
           r'''fallback = "turbo" if item.get("language","en") != "en" else "base.en"
            model = options.get("model", item.get("model") or fallback)''')
    change("web/app.js", "\"small.en\": \"Small English\", turbo:",
           "\"small.en\": \"Small English\", small: \"Small Multilingual\", turbo:")
    change("web/app.js", "\"small.en\": \"486 MB\", turbo:",
           "\"small.en\": \"486 MB\", small: \"486 MB\", turbo:")
    change("web/app.js", r'''["turbo", "turbo-int8", "large-v3", "large-v3-int8"]
          .find(id => models.includes(id))''',
           r'''["turbo", "turbo-int8", "small", "large-v3", "large-v3-int8"]
          .find(id => models.includes(id))''')
    change("web/app.js", "detail.hidden = ![\"turbo\", \"turbo-int8\"].includes(recogniser.value);",
           "detail.hidden = ![\"turbo\", \"turbo-int8\", \"small\"].includes(recogniser.value);")
    change("web/app.js", "<label>Turbo decoding<select name=\"detail\"",
           "<label>Decoding<select name=\"detail\"")
    change("web/studio.js", "[\"turbo\", \"turbo-int8\"].includes(p.model)",
           "[\"turbo\", \"turbo-int8\", \"small\"].includes(p.model)")
    change("engine/model_cache.py", "    if model == \"large-v3\" and total:",
           "    if model in {\"small\",\"large-v3\",\"turbo\"} and total:")
    change("engine/model_cache.py", "f\"Full Large V3 needs {total/1e9:.2f} GB",
           "f\"The speech model needs {total/1e9:.2f} GB")
    change("engine/transcription_overlap.py", r'''    return (os.getenv("THREADMARK_DETAIL") == "efficient"
            and os.getenv("THREADMARK_MODEL_ID") in ("turbo", "turbo-int8")
            and getattr(getattr(model, "model", None), "n_mels", 0) == 128)''',
           r'''    return (os.getenv("THREADMARK_DETAIL") == "efficient"
            and os.getenv("THREADMARK_MODEL_ID") in ("turbo", "turbo-int8", "small")
            and getattr(getattr(model, "model", None), "n_mels", 0) in (80,128))''')
    change("web/app.js", "Efficient limits repeat passes",
           "Small Multilingual uses less processing power. Efficient limits repeat passes")
    change("engine/transcription_overlap.py", "            beam_size=1, batch_size=1, without_timestamps=True, **options)",
           "            beam_size=3, batch_size=1, without_timestamps=False, **options)")
    change("engine/transcription_overlap.py", r'''        if not segments or any(
                not seg.words''',
           r'''        def missing_speech():
            if not inside:
                return False
            from audit_speech import speech_gaps
            words = [dict(start=start+w.start, end=start+w.end)
                     for segment in segments for w in (segment.words or ())]
            # The neighbouring window also hears the last few seconds.
            last = stop if round(stop*SAMPLE_RATE) >= len(audio) else stop-OVERLAP/2
            spans = [(max(a,start),min(b,last)) for a,b in inside if a < last and b > start]
            return (not words or bool(speech_gaps(words, spans)) or
                    any(w["end"]-w["start"]>3.5 for w in words))

        if not segments or missing_speech() or any(
                not seg.words''')
    change("engine/transcription_overlap.py", "beam_size=3, batch_size=1, without_timestamps=False, **options)",
           "beam_size=2, batch_size=1, without_timestamps=True, **options)")
    change("engine/inference.py", r'''    cap = 6
    if mode == "quiet":''',
           r'''    cores = _logical_cpus()
    cap = 6
    if model in ("turbo", "turbo-int8", "large-v3", "large-v3-int8", "small"):
        # Keep capacity for the display and voice detector on larger PCs.
        if cores >= 12:
            cap = min(10 if mode == "wide" else 8, cores-3)
        elif cores == 4 and mode == "balanced":
            cap = 4
    if mode == "quiet":''')
    change("engine/inference.py", "    return min(cap, max(1, _logical_cpus() - 1))",
           r'''    if cap == 4 and cores == 4:
        return 4
    return min(cap, max(1, cores-1))''')
    change("engine/channels.py", "threads = min(6, max(1, int(os.getenv(\"OMP_NUM_THREADS\", \"2\"))))",
           "threads = min(10, max(1, int(os.getenv(\"OMP_NUM_THREADS\", \"2\"))))")
    change("web/app.js", "CPU · Up to six speech decoder threads",
           "CPU · Up to ten speech decoder threads")
    change("desktop_check.py", "    \"small.en\": \"Small English\",",
           r'''    "small.en": "Small English",
    "small": "Small Multilingual",''')
    change("desktop_check.py", r'''            "--model",
            model,''',
           r'''            "--model",
            model,
            "--detail",
            "efficient",''')
    change("desktop_check.py", "Threadmark 10.3 · Compare installed models",
           "Threadmark 11.1 · Compare installed models")
    change("desktop_check.py", "Threadmark 10.3 · Local speed check",
           "Threadmark 11.1 · Local speed check")
    change("web/app.js", "const speechLanguages =",
           r'''function supportsSpeech(id, language) {
  return !language || language === "en" ||
    (!id.endsWith(".en") && !(language === "sk" && id === "small"));
}
const speechLanguages =''')
    change("web/app.js", "option.disabled = !english && option.value.endsWith(\".en\");",
           "option.disabled = !supportsSpeech(option.value, language.value);")
    change("web/app.js", "if (!english && previous.endsWith(\".en\")) {",
           "if (!supportsSpeech(previous, language.value)) {")
    change("web/app.js", "          .find(id => models.includes(id)) || \"turbo\";",
           "          .find(id => supportsSpeech(id, language.value) && models.includes(id)) || \"turbo\";")
    change("web/app.js", "        hint.textContent = (download ? \"Turbo downloads 1.62 GB on first use. \" : \"\") +",
           r'''        hint.textContent = (download ? "Turbo downloads 1.62 GB on first use. " : "") +
          (language.value === "sk" ? "Choose Turbo or Full for Slovak. " : "") +''')
    change("web/app.js", "Small Multilingual uses less processing power. Efficient limits repeat passes. Thorough checks more alternatives. Both retain word timings and speaker labels.",
           "Efficient limits repeat passes. Thorough checks more alternatives. Both keep word timings and speaker labels.")
    change("web/studio.js", r'''  const english = !project?.language || project.language === "en";
  const ids = Object.keys(modelNames).filter(id => models.includes(id) && (english || !id.endsWith(".en")));''',
           "  const ids = Object.keys(modelNames).filter(id => models.includes(id) && supportsSpeech(id, project?.language));")
    change("web/app.js", "      hint.hidden = english;",
           r'''      hint.hidden = english && recogniser.value !== "small";
      if (english && !hint.hidden) hint.textContent = "Small Multilingual is a lighter option for English and Italian. Use Turbo for Slovak.";''')
    change("pdf_export.py", "def _widths(bold):",
           r'''# Additional Slovak characters outside WinAnsi. Reserve non-whitespace
# single-byte positions inaccessible to raw text. PDF viewers use the
# Adobe glyph names for both rendering and text selection.
_SK = "ČčĎďĹĺĽľŇňŔŕŤť"
_SK_TABLE = str.maketrans(_SK, "".join(map(chr,range(14,14+len(_SK)))))
_SK_ENCODING = (b"<< /Type /Encoding /BaseEncoding /WinAnsiEncoding /Differences "
                b"[14 /Ccaron /ccaron /Dcaron /dcaron /Lacute /lacute /Lcaron /lcaron "
                b"/Ncaron /ncaron /Racute /racute /Tcaron /tcaron] >>")


def _widths(bold):''')
    change("pdf_export.py", "            return text.encode(\"cp1252\")",
           "            return text.translate(_SK_TABLE).encode(\"cp1252\")")
    change("pdf_export.py", "    page_ids, entries = [], []",
           r'''    if any(glyph in unicodedata.normalize("NFC",title) for glyph in _SK) or any(
            re.search("[ČčĎďĹĺĽľŇňŔŕŤť]",unicodedata.normalize("NFC",line)) for _,line in lines):
        for i in (2,3):
            objects[i] = objects[i].replace(b"/WinAnsiEncoding",_SK_ENCODING)
    page_ids, entries = [], []''')
    change("pdf_export.py", r'''    if any(glyph in unicodedata.normalize("NFC",title) for glyph in _SK) or any(
            re.search("[ČčĎďĹĺĽľŇňŔŕŤť]",unicodedata.normalize("NFC",line)) for _,line in lines):''',
           r'''    if not isinstance(lines,(list,tuple)):
        lines = list(lines)
    special = re.compile("[" + _SK + "]")
    if special.search(unicodedata.normalize("NFC", title)) or any(
            special.search(unicodedata.normalize("NFC",line)) for _,line in lines):''')
    change("workspace.py", "                mode = \"cuda\" if os.getenv(\"THREADMARK_ACCELERATOR\", \"\").lower() == \"cuda\" else \"balanced\"",
           r'''                # A saved CPU or quiet mode always wins. Probe NVIDIA only
                # in the isolated speech worker and keep the CPU retry.
                mode = "cuda" if os.getenv("THREADMARK_ACCELERATOR", "cuda").lower() == "cuda" else "balanced"''')
    change("web/app.js", "[\"cuda\", \"NVIDIA CUDA · Try graphics, fall back to CPU\"],",
           "[\"cuda\", \"Automatic · NVIDIA CUDA when available, otherwise CPU\"],")
    change("web/app.js", "Applies to new jobs and audio rechecks. CUDA is experimental and needs compatible NVIDIA software. Check the processor used in Overview.",
           "Automatic uses a compatible NVIDIA runtime when available. If it cannot start, transcription runs on the CPU. Overview shows the processor used.")
    change("engine/inference.py", "        elif cores == 4 and mode == \"balanced\":",
           "        elif cores == 4 and mode != \"quiet\":")
    change("engine/recheck.py", "    configure(request.get(\"language\",\"en\"), request[\"model\"])",
           r'''    configure(request.get("language","en"), request["model"])
    # An explicit second listen uses the full search, even for a fast job.
    os.environ["THREADMARK_DETAIL"] = "thorough"''')
    change("web/app.js", r'''        hint.textContent = (download ? "Turbo downloads 1.62 GB on first use. " : "") +
          (language.value === "sk" ? "Choose Turbo or Full for Slovak. " : "") +
          "Transcribes in " + speechLanguages[language.value].split(" · ")[0] +
          ". Automatic overlap suggestions are off. Analysis tools are designed for English.";''',
           r'''        hint.textContent = (download ? "Turbo downloads 1.62 GB on first use. " : "") +
          (language.value === "sk" ? "Slovak works with Turbo and Full. " : "Italian stays in the original language. ") +
          "Automatic overlap suggestions are off. Analysis tools are designed for English.";''')
    change("pdf_export.py", "def _widths(bold):",
           r'''def _unicode_map():
    """Keep PDF selection and copy independent of a viewer's glyph-name table."""
    lines = ["/CIDInit /ProcSet findresource begin", "12 dict begin", "begincmap",
             "/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def",
             "/CMapName /ThreadmarkLatin def", "/CMapType 2 def",
             "1 begincodespacerange", "<00> <FF>", "endcodespacerange"]
    pairs = [(14+i, letter) for i,letter in enumerate(_SK)]
    for code in range(32,256):
        letter = bytes([code]).decode("cp1252",errors="ignore")
        if letter:
            pairs.append((code,letter))
    for offset in range(0,len(pairs),96):
        group = pairs[offset:offset+96]
        lines.append(f"{len(group)} beginbfchar")
        lines.extend(f"<{code:02X}> <{ord(letter):04X}>" for code,letter in group)
        lines.append("endbfchar")
    lines.extend(["endcmap", "CMapName currentdict /CMap defineresource pop", "end", "end"])
    data = zlib.compress(("\n".join(lines)+"\n").encode("ascii"))
    return (f"<< /Length {len(data)} /Filter /FlateDecode >>\nstream\n".encode("ascii")
            + data + b"\nendstream")


def _widths(bold):''')
    change("pdf_export.py", r'''        for i in (2,3):
            objects[i] = objects[i].replace(b"/WinAnsiEncoding",_SK_ENCODING)''',
           r'''        objects.append(_unicode_map())
        for i in (2,3):
            objects[i] = objects[i].replace(b"/WinAnsiEncoding",_SK_ENCODING+b" /ToUnicode 5 0 R")''')
    shutil.copyfile(Path(__file__).parent/'additions/engine/speech_language.py',app/'engine/speech_language.py')
    for file in [*app.glob("*.py"),*app.glob("engine/*.py")]:
        compile(file.read_bytes(),file.name,"exec")


if __name__=="__main__":
    apply(Path.cwd())
