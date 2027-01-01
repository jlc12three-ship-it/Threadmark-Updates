"""Narrow desktop changes against the verified 12.0 installer payload."""
from pathlib import Path
import shutil,sys
ROOT=Path(__file__).resolve().parent
MODEL='overlap-221'

def change(app,path,old,new):
    p=app/path;s=p.read_bytes().decode('utf8')
    if s.count(old)!=1:raise ValueError(f'{path}: expected one exact source anchor, got {s.count(old)}')
    p.write_bytes(s.replace(old,new).encode('utf8'))

def apply(app):
    app=Path(app).resolve()
    change(app,'release.py','VERSION = "12.0"','VERSION = "12.1"')
    change(app,'web/index.html','aria-label="Installed version">12.0','aria-label="Installed version">12.1')
    change(app,'workspace.py','"large-v3", "rapid", *COMPACT_MODELS','"large-v3", "rapid", "overlap-221", *COMPACT_MODELS')
    change(app,'workspace.py','    for path in sorted([engine / "models.json", engine / "assets/silero_vad_v5.onnx", *scripts]):','    if item["model"] == "overlap-221": scripts.append(engine / "preview_component.json")\n    for path in sorted([engine / "models.json", engine / "assets/silero_vad_v5.onnx", *scripts]):')
    change(app,'workspace.py','            language = validate(item.get("language","en"), model)','            if model == "overlap-221": model = "rapid"  # established local recheck route\n            language = validate(item.get("language","en"), model)')
    change(app,'engine/speech_language.py','    if language in RAPID_UNQUALIFIED','    if model == "overlap-221" and language != "en":\n        raise ValueError("The experimental overlap engine is English-only.")\n    if language in RAPID_UNQUALIFIED')
    change(app,'engine/run.py','"large-v3-int8", "rapid"])','"large-v3-int8", "rapid", "overlap-221"])')
    change(app,'engine/run.py','def process(args):\n    if args.speakers == "stereo":','''def process(args):
    if args.model == "overlap-221":
        from preview_bridge import try_preview, MODEL
        from transcription_overlap import SAMPLE_RATE, decode_audio
        reason = "separate-channel recording uses the established engine"
        if args.speakers != "stereo":
            progress(1, "Preparing audio")
            with tempfile.TemporaryFile() as pcm:
                audio = decode_audio(args.audio, SAMPLE_RATE, storage=pcm)
                result, reason = try_preview(args, audio, progress, collect_segments, device_notice)
                if result is not None:
                    from recording import levels, stream_info
                    result["evidence"].update(stream_info(args.audio), **levels(audio))
                    return result
        # No partially recognised text is published. Explicitly identify the
        # fallback in saved evidence and run the original path unchanged.
        progress(1, "Experimental overlap unavailable · using Rapid")
        args.model = "rapid"
        os.environ["THREADMARK_MODEL_ID"] = "rapid"
        result = process(args)
        result["evidence"]["experimentalEngine"] = {"version":"22.1", "fallback":True, "reason":reason}
        result["notes"] = (result.get("notes", "") + "\\nExperimental overlap mode was unavailable; this transcript used the established Rapid engine.").strip()
        return result
    if args.speakers == "stereo":''')
    change(app,'web/app.js','function supportsSpeech(id, language) {','function supportsSpeech(id, language) {\n  if (id === "overlap-221") return !language || language === "en";')
    change(app,'web/app.js','rapid: "Rapid · CPU (Experimental)",','rapid: "Rapid · CPU (Experimental)", "overlap-221": "Overlap 22.1 · English preview",')
    change(app,'web/app.js','      if (recogniser.value === "rapid") {','''      if (recogniser.value === "overlap-221") {
        hint.hidden = false;
        hint.textContent = "Experimental English overlap engine. Choose automatic speakers and Efficient; supported recordings are 15 seconds–3 minutes. First use downloads several GB and prepares models locally (10 GB free required). Existing Rapid is the fallback; audio never leaves this device.";
        detail.hidden = false;
        advice.hidden = false;
        advice.textContent = "Not yet independently quality-qualified. Review simultaneous speech and do not use for critical transcripts.";
        return;
      }
      if (recogniser.value === "rapid") {''')
    change(app,'web/app.js','rapid: "488 MB",','rapid: "488 MB", "overlap-221": "several GB",')
    change(app,'engine/model_cache.py','    try:\n        return all((folder / name).is_file()', '''    if group == "overlap-221":
        # Display only: actual preview worker verifies every model digest.
        try:
            import json
            p=folder/"verified-221"
            d=json.loads((p/"ready.json").read_text(encoding="utf8"))
            return d["version"]=="22.1-preview" and bool(d["files"]) and all(
                (p/r[0]).resolve().is_relative_to(p.resolve()) and (p/r[0]).is_file() and (p/r[0]).stat().st_size==r[1]
                for r in d["files"])
        except (OSError,ValueError,KeyError,TypeError):return False
    try:
        return all((folder / name).is_file()''')
    for n in ('preview_bridge.py','preview_job.py','preview_component.py'):
        p=app/'engine'/n
        if p.exists():raise ValueError('Unexpected preview module')
        shutil.copyfile(ROOT/n,p)
    change(app,'web/app.js','id=appVersion>12.0</span>','id=appVersion>12.1</span>')
    change(app,'desktop_check.py','Threadmark 12.0 · Compare installed models','Threadmark 12.1 · Compare installed models')
    change(app,'desktop_check.py','Threadmark 12.0 · Local speed check','Threadmark 12.1 · Local speed check')
    print('PASS narrow 12.1 desktop integration')

if __name__=='__main__':apply(Path(sys.argv[1]))
